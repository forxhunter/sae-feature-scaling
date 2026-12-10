#!/usr/bin/env python3
"""Blocks 20, 40 and 70 under the protocol of study13 (random validation, wide grid, Spearman).

For each block, the per-block Top-k SAE of the same release is applied to that block's
output (stores from extract_layers.py). Representations: dense input, per-token standardized
input, pre-Top-k code, Top-k code; conventions: the nested pool (z-scoring, four floors,
centring) plus selection on validation. Output: outputs/study14/{assay}.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from study6_conditioning import diagnostics, topk_matrix
from study13_main import NESTED_POOL, random_folds, run

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
LAYERS = (20, 40, 70)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    sae = {}
    for L in LAYERS:
        w = load_file(str(ROOT / f"models/sae6b/layer_{L}.safetensors"))
        sae[L] = (w["W_enc"].float().numpy(), w["b_dec"].float().numpy())
    dst = args.out_dir / "study14"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        ref = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        lay = torch.load(args.out_dir / "layer_stores" / f"{assay}.pt", weights_only=False)
        y = ref["y"].numpy().astype(np.float64)
        assign = random_folds(len(y), 5, 11)
        rows = []
        for L in LAYERS:
            E = lay["dense"][L].float().numpy()
            W, b = sae[L]
            Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
            P = np.maximum((Z - b) @ W, 0.0).astype(np.float32)
            T = topk_matrix(P, 64)
            for rep, X in (("dense", E), ("zscored", Z), ("preact", P), ("topk", T)):
                dg = diagnostics(X, len(y)) if rep in ("preact", "topk") else {}
                for r in run(X, y, assign, NESTED_POOL, "random"):
                    rows.append(dict(assay=assay, layer=L, rep=rep, **r,
                                     **{f"d_{k}": v for k, v in dg.items()}))
            del E, Z, P, T
            gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} done", flush=True)


if __name__ == "__main__":
    main()
