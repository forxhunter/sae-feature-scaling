#!/usr/bin/env python3
"""Layer-60 dense activations at the mutated residue, for a layer-matched control.

The released feature stores pair a layer-60 SAE representation with a dense control
taken from the *final* layer, so any sparse-against-dense comparison drawn from
them also varies depth. This script extracts the missing piece: the raw layer-60
hidden state at the mutated residue, which is the exact input the SAE encoder sees.

It reproduces the forward pass of ``scripts/extract_part2_posresolved.py``
(``forward_rows``, lines 59-82), which already computes this tensor as ``rows60``
and then discards it after feeding the SAE. Tokenizer, BOS offset, 1,024-token
truncation, float16 precision, length-sorted batching, and the out-of-memory
fallback are all kept identical so the new store is comparable to the existing
ones. The mean-pool branch is dropped: it dominates the runtime and is not needed
for a position-resolved control.

Because the store must be interchangeable with the existing ones, the script
verifies itself rather than trusting the reproduction: it re-encodes the extracted
activations through the same layer-60 SAE and compares the result against the
stored ``{ds}__sae_pos.pt``. The comparison deliberately does not require identical
top-64 supports. The encoder ends in a hard rank cut, so a single float16 rounding
difference swaps a near-tied pair at the 64th position; on KRAS this affects about
4% of rows and never more than one feature per row, with the swapped features
sitting at magnitude 1.4 against an active mean of 3.6. What is checked instead is
that the retained coordinates agree (correlation above 0.999) and that swapped
features lie at the bottom of the active set, which is the signature of a boundary
tie rather than of a different model.

Writes ``outputs/part2/stores/{ds}__dense_l60_pos.pt`` as
``{keys, positions, embeddings}``, the format ``load_dataset`` already reads.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import torch

ROOT = Path("/mnt/storage/2026_Multi")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

MAX_LEN = 1024


def build_model(device, dtype):
    from compute_plm_plausibility import load_weights_with_head
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    tok = get_esmc_model_tokenizers()
    model = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False).eval()
    load_weights_with_head(model, ROOT / "models/esmc6b")
    model.to(device=device, dtype=dtype)
    return model


def load_sae(device, dtype):
    from peer_embedding_benchmark.esmc_sae import load_sae_layer

    from multi_objective_pipeline import SAE6B_LAYER60_DIR

    sae_dir = Path(SAE6B_LAYER60_DIR)
    if not sae_dir.exists():
        sae_dir = ROOT / "models/sae6b-layer60"
    return load_sae_layer(sae_dir, layer=60, device=device, dtype=dtype)


def extract(model, seqs, positions, device):
    """Layer-60 hidden state at each mutated residue. Mirrors forward_rows."""
    inputs = model._tokenize(seqs).to(device)
    with torch.inference_mode():
        out = model(inputs)
        hs60 = out.hidden_states[59]
        b = inputs.shape[0]
        tok_idx = torch.tensor([p + 1 for p in positions], device=device)  # BOS offset
        rows60 = hs60[torch.arange(b, device=device), tok_idx]
        result = rows60.float().cpu()
    del inputs, out, hs60, rows60
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["oxda", "kras", "pten", "rbd"])
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/part2/manifests")
    ap.add_argument("--stores-dir", type=Path, default=ROOT / "outputs/part2/stores")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--verify-sample", type=int, default=256,
                    help="variants per library used for the SAE round-trip check")
    args = ap.parse_args()

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    model = build_model(device, dtype)
    sae = load_sae(device, dtype)
    print(f"[setup] device={device} dtype={dtype} batch={args.batch_size}", flush=True)

    for ds in args.datasets:
        man = pd.read_csv(args.manifest_dir / f"{ds}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        keys = var["mutant"].astype(str).tolist()
        seqs = [str(s)[:MAX_LEN] for s in var["sequence"]]
        poss = [int(p) for p in var["position"]]
        n = len(var)

        # Length-sorted batching, as in the original extractor.
        order = sorted(range(n), key=lambda i: len(seqs[i]))
        inv = [0] * n
        for pos, o in enumerate(order):
            inv[o] = pos
        ss = [seqs[i] for i in order]
        pp = [poss[i] for i in order]

        rows = [None] * n
        t0 = time()
        bs = args.batch_size
        cur = 0
        while cur < n:
            end = min(cur + bs, n)
            try:
                chunk = extract(model, ss[cur:end], pp[cur:end], device)
                for j in range(end - cur):
                    rows[cur + j] = chunk[j]
                cur = end
                bs = args.batch_size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    rows[cur] = torch.zeros(2560)
                    print(f"  [OOM] skipped 1 at len={len(ss[cur])}", flush=True)
                    cur += 1
                    bs = args.batch_size
                else:
                    bs = max(1, bs // 2)
                    print(f"  [OOM] retry at bs={bs}", flush=True)
            if cur % (args.batch_size * 50) < args.batch_size:
                torch.cuda.empty_cache()
                print(f"  [{ds}] {cur}/{n}", flush=True)

        E = torch.stack([rows[inv[i]] for i in range(n)]).float()
        dt = time() - t0
        print(f"[{ds}] extracted {tuple(E.shape)} in {dt:.0f}s ({n / dt:.1f} seq/s)", flush=True)

        # Verification gate: the SAE encoder applied to these activations must
        # reproduce the released sparse store.
        ref = torch.load(args.stores_dir / f"{ds}__sae_pos.pt", map_location="cpu",
                         weights_only=False)
        if [str(k) for k in ref["keys"]] != keys:
            raise RuntimeError(f"{ds}: key order does not match the released SAE store")
        m = min(args.verify_sample, n)
        idx = torch.linspace(0, n - 1, m).long()
        got = []
        for s in range(0, m, args.batch_size):
            with torch.inference_mode():
                got.append(sae(E[idx[s : s + args.batch_size]].to(device=device, dtype=dtype))
                           .float().cpu())
        got = torch.cat(got)
        want = ref["embeddings"][idx].float()

        gs, ws = got != 0, want != 0
        shared = (gs & ws).sum(dim=1).float()
        shared_mean = float(shared.mean())
        both = gs & ws
        corr = float(np.corrcoef(got[both].numpy(), want[both].numpy())[0, 1])
        swapped = torch.cat([got[gs & ~ws], want[ws & ~gs]])
        active_median = float(got[gs].median())
        swap_median = float(swapped.median()) if swapped.numel() else 0.0

        print(f"[{ds}] SAE round-trip on {m} variants: shared support "
              f"{shared_mean:.2f}/64, correlation {corr:.7f}, swapped-feature median "
              f"magnitude {swap_median:.2f} vs active median {active_median:.2f}", flush=True)

        # The encoder ends in a hard top-64 cut, so a float16 rounding difference at
        # the 64th rank swaps a near-tied pair. Testing exact support equality would
        # therefore test the discretization rather than the activations. The checks
        # below test the continuous quantity instead: the retained coordinates must
        # agree almost exactly, and any swapped feature must sit at the bottom of the
        # active set, which is where a boundary tie lives. A genuine model or
        # precision mismatch fails all three.
        if shared_mean < 63.0 or corr < 0.999 or (
            swapped.numel() and swap_median > active_median
        ):
            raise RuntimeError(
                f"{ds}: extracted layer-60 activations do not reproduce the released SAE "
                f"store (shared support {shared_mean:.2f}/64, correlation {corr:.6f}, "
                f"swap median {swap_median:.2f} vs active median {active_median:.2f}). "
                f"This environment does not match the original extraction; do not use "
                f"this store."
            )

        out = args.stores_dir / f"{ds}__dense_l60_pos.pt"
        torch.save({"keys": keys, "positions": poss, "embeddings": E}, out)
        print(f"[saved] {out}", flush=True)
        del E, rows, ref
        torch.cuda.empty_cache()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
