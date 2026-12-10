#!/usr/bin/env python3
"""Matched reductions, the extended penalty grid, and the k sweep under a random validation split.

study10 (--val random) re-ran every representation and scaling convention with the inner
validation set drawn at random from the training split. This script completes the move to
that protocol for the analyses that study10 does not cover:

    preact | zwide           the pre-Top-k code, z-scored, penalty grid extended to 1e9
    random_k, global_thresh, pca_64, rand_proj_topk under z, floor0.25, centre
    k sweep: Top-k codes for k in KS under z and floor0.25, with k chosen on validation
             within each fold ("nested") and, for reference only, on the test score ("oracle")

Folds, validation draw, seeds and arms are those of study10 and study3/study5.

Output: outputs/study12/{assay}.csv (long format: rep, conv, r2)
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import study10_scaling_matrix as s10
from scaleup_analyze import load_sae_weights
from study3_topk_specific import build_arm, pca_reduce
from study6_conditioning import r2, topk_matrix

HERE = Path(__file__).resolve().parent
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]


def split(rest, f):
    cut = max(2, int(0.85 * len(rest)))
    perm = np.random.default_rng(2000 + f).permutation(len(rest))
    return np.sort(rest[perm[:cut]]), np.sort(rest[perm[cut:]])


def k_sweep(P, y, assign, conv):
    """Pooled R2 per k, plus nested (validation-chosen) and oracle k."""
    n = len(y)
    pred = {k: np.zeros(n) for k in KS}
    val = {k: [] for k in KS}
    nested = np.zeros(n)
    for f in range(int(assign.max()) + 1):
        te = np.flatnonzero(assign == f)
        tr, va = split(np.flatnonzero(assign != f), f)
        best = None
        for k in KS:
            T = topk_matrix(P, k) if k < P.shape[1] else P
            v, pred[k][te] = s10.fold_fit(T, y, tr, va, te, conv, n)
            del T
            if best is None or v > best[0]:
                best = (v, k)
        nested[te] = pred[best[1]][te]
        gc.collect()
    out = {f"k{k}": r2(y, pred[k]) for k in KS}
    out["nested"] = r2(y, nested)
    out["oracle"] = max(out[f"k{k}"] for k in KS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    s10.VAL_MODE = "random"
    W_enc, b_dec = load_sae_weights()
    dst = args.out_dir / "study12"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        n = len(y)
        assign = s10.random_folds(n, 5)
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        rows = []

        def rec(rep, X, convs):
            res, _ = s10.run(X, y, assign, convs)
            for c, v in res.items():
                rows.append(dict(assay=assay, rep=rep, conv=c, r2=v))

        G = np.random.default_rng(zlib.crc32(assay.encode())).normal(
            scale=1.0 / np.sqrt(Z.shape[1]), size=W_enc.shape).astype(np.float32)
        R = np.maximum((Z - b_dec) @ G, 0.0).astype(np.float32)
        del G
        rec("rand_proj_topk", topk_matrix(R, 64), ("z", "floor0.25", "center"))
        del R
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z, E
        rec("preact", P, ("zwide",))
        for arm in ("random_k", "global_thresh"):
            rec(arm, build_arm(arm, P, np.random.default_rng(7)), ("z", "floor0.25", "center"))
        rec("pca_64", pca_reduce(P, 64), ("z", "floor0.25", "center"))
        for conv in ("z", "floor0.25"):
            for key, v in k_sweep(P, y, assign, conv).items():
                rows.append(dict(assay=assay, rep="ksweep", conv=f"{conv}|{key}", r2=v))
        del P
        gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} done", flush=True)


if __name__ == "__main__":
    main()
