#!/usr/bin/env python3
"""Activations of blocks 20, 40 and 70 of ESMC-6B computed in float32, for a precision check.

extract_fp32_l60.py repeated the block-60 forward pass in float32. The stores of the other
three blocks (extract_layers.py) also come from a float16 model, so the same question
applies to them. This script runs one float32 forward pass through the first 70 blocks and
keeps the output of blocks 20, 40 and 70 at the mutated residue.

Blocks after the 70th do not feed the earlier ones, so dropping them is exact. The first
batch is checked against model(...).hidden_states, and every assay is compared with the
float16 store of the same block.

Output: outputs/fp32_layer_stores/{assay}.pt  (keys, positions, dense32 = {block: [n, 2560]})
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
BLOCKS = (20, 40, 70)


def forward_blocks(model, tokens):
    """Outputs of the blocks in BLOCKS for a batch of token ids, {block: [B, L, D]}."""
    sequence_id = tokens != model.tokenizer.pad_token_id
    x = model.embed(tokens)
    chain_id = torch.ones(size=x.shape[:-1], dtype=torch.int64, device=x.device)
    out = {}
    for i, block in enumerate(model.transformer.blocks[:max(BLOCKS)], 1):
        x = block(x, sequence_id, None, None, chain_id)
        if i in BLOCKS:
            out[i] = x
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assays", nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--dst", default="fp32_layer_stores")
    args = ap.parse_args()

    src = args.out_dir / "scaleup_stores"
    ref_layers = args.out_dir / "layer_stores"
    dst = args.out_dir / args.dst
    dst.mkdir(exist_ok=True)
    man_dir = args.out_dir / "scaleup_manifests"
    names = args.assays or sorted(p.stem for p in src.glob("*.pt"))
    todo = [a for a in names if not (dst / f"{a}.pt").exists()]
    print(f"[setup] {len(names)} assays requested, {len(todo)} to do", flush=True)
    if not todo:
        return

    model = build_model("cpu", torch.float32)
    del model.transformer.blocks[max(BLOCKS):]
    gc.collect()
    model.to(args.device)
    print(f"[setup] float32, {len(model.transformer.blocks)} blocks on {args.device}, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)

    checked = False
    for k, assay in enumerate(todo, 1):
        ref = torch.load(src / f"{assay}.pt", map_location="cpu", weights_only=False)
        lay = torch.load(ref_layers / f"{assay}.pt", map_location="cpu", weights_only=False)
        man = pd.read_csv(man_dir / f"{assay}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        seqs = [str(s)[:MAX_LEN] for s in var["sequence"]]
        poss = [int(p) for p in var["position"]]
        keep = [i for i, p in enumerate(poss) if p < MAX_LEN]
        var = var.iloc[keep].reset_index(drop=True)
        seqs = [seqs[i] for i in keep]
        poss = [poss[i] for i in keep]
        if var["mutant"].astype(str).tolist() != ref["keys"] or lay["keys"] != ref["keys"]:
            raise RuntimeError(f"{assay}: row order differs from the float16 stores")
        n = len(var)
        rows = {L: torch.zeros(n, 2560, dtype=torch.float32) for L in BLOCKS}
        t0 = time()
        with torch.inference_mode():
            for s in range(0, n, args.batch_size):
                e = min(s + args.batch_size, n)
                tokens = model._tokenize(seqs[s:e]).to(args.device)
                h = forward_blocks(model, tokens)
                if not checked:
                    full = model(tokens).hidden_states
                    for L in BLOCKS:
                        if not torch.equal(full[L - 1], h[L]):
                            raise RuntimeError(f"custom forward differs from model(...) at block {L}")
                    checked = True
                    del full
                tok = torch.tensor([p + 1 for p in poss[s:e]], device=args.device)  # BOS offset
                ar = torch.arange(e - s, device=args.device)
                for L in BLOCKS:
                    rows[L][s:e] = h[L][ar, tok].float().cpu()
                del tokens, h
        rel = {}
        for L in BLOCKS:
            ref16 = lay["dense"][L].float()
            rel[L] = ((rows[L] - ref16).norm(dim=1) / rows[L].norm(dim=1)).median().item()
        torch.save(dict(keys=ref["keys"], positions=ref["positions"], dense32=rows),
                   dst / f"{assay}.pt")
        dt = time() - t0
        print(f"[{k}/{len(todo)}] {assay}: n={n} L={len(seqs[0])} {dt:.0f}s ({n / dt:.1f} seq/s) "
              "median relative difference to float16 store "
              + " ".join(f"b{L} {rel[L]:.2e}" for L in BLOCKS)
              + f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        del rows, ref, lay
        gc.collect()
        torch.cuda.empty_cache()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
