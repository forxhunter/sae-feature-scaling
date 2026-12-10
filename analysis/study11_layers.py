#!/usr/bin/env python3
"""The stage decomposition repeated with the released SAEs for three other ESMC-6B blocks.

Each block in the all-layers release has its own Top-k SAE (k=64, 16,384 latents), trained
separately, so blocks 20, 40 and 70 give three further SAEs on inputs of different depth.
For every assay and block the script fits the dense input, the pre-Top-k code and the Top-k
code under per-feature z-scoring, the 25th-percentile variance floor, and centring, with
the same folds and protocol as study10 (random folds only).

Input: outputs/layer_stores/{assay}.pt (extract_layers.py) and the labels in
outputs/scaleup_stores/{assay}.pt. Output: outputs/study11/{assay}.csv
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
import study10_scaling_matrix as s10
from study10_scaling_matrix import random_folds, run

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
LAYERS = (20, 40, 70)
CONVS = ("z", "floor0.25", "center")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--val", choices=("storage", "random"), default="storage")
    args = ap.parse_args()
    s10.VAL_MODE = args.val
    sae = {}
    for L in LAYERS:
        w = load_file(str(ROOT / f"models/sae6b/layer_{L}.safetensors"))
        sae[L] = (w["W_enc"].float().numpy(), w["b_dec"].float().numpy())
    dst = args.out_dir / ("study11" if args.val == "storage" else "study11_rv")
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        src = args.out_dir / "layer_stores" / f"{assay}.pt"
        if not src.exists():
            continue
        ref = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        lay = torch.load(src, weights_only=False)
        y = ref["y"].numpy().astype(np.float64)
        rows = []
        for L in LAYERS:
            E = lay["dense"][L].float().numpy()
            ok = np.isfinite(y) & np.isfinite(E).all(axis=1)
            E_, y_ = E[ok], y[ok]
            assign = random_folds(len(y_), 5)
            W, b = sae[L]
            res, _ = run(E_, y_, assign, CONVS)
            for c, v in res.items():
                rows.append(dict(assay=assay, layer=L, rep="dense", conv=c, r2=v))
            Z = ((E_ - E_.mean(1, keepdims=True)) / (E_.std(1, keepdims=True) + 1e-5)).astype(np.float32)
            P = np.maximum((Z - b) @ W, 0.0).astype(np.float32)
            del Z
            for rep, X in (("preact", P), ("topk", topk_matrix(P, 64))):
                res, _ = run(X, y_, assign, CONVS)
                dg = diagnostics(X, len(y_))
                for c, v in res.items():
                    rows.append(dict(assay=assay, layer=L, rep=rep, conv=c, r2=v,
                                     **{f"d_{k}": val for k, val in dg.items()}))
            del P
            gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} done", flush=True)


if __name__ == "__main__":
    main()
