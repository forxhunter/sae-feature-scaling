#!/usr/bin/env python3
"""Block-60 activations of ESMC-6B computed in float32, for a precision check.

The stores used by every analysis (scaleup_extract.py) ran the model in float16 and kept
the block-60 activation in float16. The rarely active latents of the pre-Top-k code have
small activations, so they could be produced by that precision. This
script repeats the forward pass in float32 so the two can be compared row by row.

Only blocks 1 to 60 are loaded on the device. The block-60 output does not depend on later
blocks, so dropping them is exact and keeps the float32 weights within the card. The
forward pass below is the non-flash path of ESMC.forward and TransformerStack.forward
without the list of hidden states; it is checked against model(...) on the first batch.

Rows, order, window and filter are those of scaleup_extract.py, and the keys are checked
against the float16 store.

Output: outputs/fp32_stores/{assay}.pt  (keys, positions, dense32)
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import time

import pandas as pd
import torch

from extract_dense_l60 import MAX_LEN, build_model

HERE = Path(__file__).resolve().parent
BLOCK = 60


def forward_block(model, tokens):
    """Output of block BLOCK for a batch of token ids, [B, L, D]."""
    sequence_id = tokens != model.tokenizer.pad_token_id
    x = model.embed(tokens)
    chain_id = torch.ones(size=x.shape[:-1], dtype=torch.int64, device=x.device)
    for block in model.transformer.blocks[:BLOCK]:
        x = block(x, sequence_id, None, None, chain_id)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assays", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    src = args.out_dir / "scaleup_stores"
    dst = args.out_dir / "fp32_stores"
    dst.mkdir(exist_ok=True)
    man_dir = args.out_dir / "scaleup_manifests"
    todo = [a for a in args.assays if not (dst / f"{a}.pt").exists()]
    print(f"[setup] {len(args.assays)} assays requested, {len(todo)} to do", flush=True)
    if not todo:
        return

    model = build_model("cpu", torch.float32)
    del model.transformer.blocks[BLOCK:]
    gc.collect()
    model.to(args.device)
    print(f"[setup] float32, {len(model.transformer.blocks)} blocks on {args.device}, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)

    checked = False
    for k, assay in enumerate(todo, 1):
        ref = torch.load(src / f"{assay}.pt", map_location="cpu", weights_only=False)
        man = pd.read_csv(man_dir / f"{assay}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        seqs = [str(s)[:MAX_LEN] for s in var["sequence"]]
        poss = [int(p) for p in var["position"]]
        keep = [i for i, p in enumerate(poss) if p < MAX_LEN]
        var = var.iloc[keep].reset_index(drop=True)
        seqs = [seqs[i] for i in keep]
        poss = [poss[i] for i in keep]
        if var["mutant"].astype(str).tolist() != ref["keys"]:
            raise RuntimeError(f"{assay}: row order differs from the float16 store")
        n = len(var)
        rows = torch.zeros(n, 2560, dtype=torch.float32)
        t0 = time()
        with torch.inference_mode():
            for s in range(0, n, args.batch_size):
                e = min(s + args.batch_size, n)
                tokens = model._tokenize(seqs[s:e]).to(args.device)
                h = forward_block(model, tokens)
                if not checked:
                    full = model(tokens).hidden_states[BLOCK - 1]
                    if not torch.equal(full, h):
                        raise RuntimeError("custom forward differs from model(...)")
                    checked = True
                    del full
                tok = torch.tensor([p + 1 for p in poss[s:e]], device=args.device)  # BOS offset
                rows[s:e] = h[torch.arange(e - s, device=args.device), tok].float().cpu()
                del tokens, h
        ref16 = ref["dense"].float()
        rel = ((rows - ref16).norm(dim=1) / rows.norm(dim=1)).median().item()
        torch.save(dict(keys=ref["keys"], positions=ref["positions"], dense32=rows),
                   dst / f"{assay}.pt")
        dt = time() - t0
        print(f"[{k}/{len(todo)}] {assay}: n={n} L={len(seqs[0])} {dt:.0f}s ({n / dt:.1f} seq/s) "
              f"median relative difference to float16 store {rel:.2e} "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        del rows, ref
        gc.collect()
        torch.cuda.empty_cache()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
