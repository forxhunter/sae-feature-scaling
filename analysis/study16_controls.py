#!/usr/bin/env python3
"""Further controls for the block-60 analysis, under the protocol of study13.

1. Test-only clipping: the penalty is selected exactly as under z-scoring (unclipped
   validation values), and only the standardized test values are clipped to the training
   range of each column, so the intervention acts at prediction time alone. Run for all
   columns and for rare columns only.
2. Fold permutations 12 and 13 for the per-token standardized input and the random
   projection, so that step costs and the random-projection lead can be compared across
   three permutations.
3. The global magnitude threshold and rank-64 PCA refitted inside each fold on fitting rows
   only (study13 fitted them on all rows of an assay, without outcomes).
4. Weak baselines with a grid extended to 10^12: random retention of 64 latents per variant,
   and a fixed random subset of 64 latents shared by all variants.
5. Mechanism diagnostics on the z-scored pre-Top-k code (fold 0): for test entries whose
   standardized value exceeds 100, the share coming from columns active on fewer than 1% of
   fitting rows, and the ratio of the test value to the largest training value of the column.

Output: outputs/study16/{assay}.csv
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

import study13_main as m
from scaleup_analyze import load_sae_weights
from study3_topk_specific import build_arm
from study6_conditioning import r2, topk_matrix

HERE = Path(__file__).resolve().parent
WIDE = [10.0 ** e for e in range(-4, 13)]


def ridge_select(S, y, tr, va, grid):
    A = S[tr].astype(np.float64)
    c = float(y[tr].mean())
    dual = A.shape[1] > A.shape[0]
    M = A @ A.T if dual else A.T @ A
    ev, U = np.linalg.eigh((M + M.T) / 2.0)
    ev = np.clip(ev, 0.0, None)
    yc = y[tr] - c
    proj = U.T @ yc if dual else U.T @ (A.T @ yc)
    best = None
    for i, a in enumerate(grid):
        w = A.T @ (U @ (proj / (ev + a))) if dual else U @ (proj / (ev + a))
        sc = r2(y[va], S[va].astype(np.float64) @ w + c)
        if best is None or sc > best[0]:
            best = (sc, w, c, i)
    return best


def scaled(X, tr, conv):
    Xtr = X[tr]
    sd = Xtr.std(axis=0)
    live = sd > 0
    mu = Xtr[:, live].mean(axis=0)
    s = sd[live]
    if conv.startswith("floor"):
        s = np.maximum(s, np.quantile(s, float(conv[5:])))
    elif conv == "center":
        s = np.ones_like(s)
    S = ((X[:, live] - mu) / s).astype(np.float32)
    rare = (Xtr[:, live] > 0).sum(axis=0) < 0.01 * len(tr)
    return S, rare


def run_testclip(X, y, assign, which):
    """z-scoring, penalty selected on unclipped validation, clipped test values."""
    n = len(y)
    pred = np.zeros(n)
    for f in range(5):
        te = np.flatnonzero(assign == f)
        tr, va = m.inner_split(np.flatnonzero(assign != f), f, "random")
        S, rare = scaled(X, tr, "z")
        _, w, c, _ = ridge_select(S, y, tr, va, m.GRID)
        lo, hi = S[tr].min(axis=0), S[tr].max(axis=0)
        cols = np.ones(S.shape[1], bool) if which == "all" else rare
        T = S[te].copy()
        T[:, cols] = np.clip(T[:, cols], lo[cols], hi[cols])
        pred[te] = T.astype(np.float64) @ w + c
    return r2(y, pred), stats.spearmanr(y, pred).statistic


def run_perfold(P, y, assign, builder, conv, grid):
    """Representation rebuilt inside each fold from fitting rows only."""
    n = len(y)
    pred = np.zeros(n)
    edge = 0
    for f in range(5):
        te = np.flatnonzero(assign == f)
        tr, va = m.inner_split(np.flatnonzero(assign != f), f, "random")
        X = builder(P, tr)
        S, _ = scaled(X, tr, conv)
        _, w, c, i = ridge_select(S, y, tr, va, grid)
        edge += i in (0, len(grid) - 1)
        pred[te] = S[te].astype(np.float64) @ w + c
    return r2(y, pred), stats.spearmanr(y, pred).statistic, edge / 5


def global_thresh_fold(P, tr):
    keep = len(tr) * 64
    flat = P[tr].reshape(-1)
    thr = np.partition(flat, -keep)[-keep]
    return np.where(P >= thr, P, 0.0).astype(np.float32)


def pca_fold(P, tr, rank=64):
    mu = P[tr].mean(axis=0)
    _, _, Vt = np.linalg.svd((P[tr] - mu).astype(np.float64), full_matrices=False)
    return ((P - mu) @ Vt[:rank].T).astype(np.float32)


def mechanism(P, y, assign):
    f = 0
    te = np.flatnonzero(assign == f)
    tr, _ = m.inner_split(np.flatnonzero(assign != f), f, "random")
    S, rare = scaled(P, tr, "z")
    big = np.abs(S[te]) > 100
    n_big = int(big.sum())
    from_rare = float(big[:, rare].sum() / max(n_big, 1))
    Xlive = P[:, P[tr].std(axis=0) > 0]
    trmax = Xlive[tr].max(axis=0)
    ratio = Xlive[te] / np.where(trmax > 0, trmax, np.nan)
    r_big = ratio[big]
    support = (Xlive[tr] > 0).sum(axis=0)
    sup_big = np.broadcast_to(support, big.shape)[big]
    return dict(n_big=n_big, share_big_rare=from_rare,
                median_ratio_big=float(np.nanmedian(r_big)) if n_big else np.nan,
                share_big_ratio_gt1=float(np.nanmean(r_big > 1)) if n_big else np.nan,
                median_support_big=float(np.median(sup_big)) if n_big else np.nan,
                n_rare=int(rare.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    W_enc, b_dec = load_sae_weights()
    o = args.out_dir
    dst = o / "study16"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        n = len(y)
        F = {s: m.random_folds(n, 5, s) for s in (11, 12, 13)}
        rows = []

        def add(rep, conv, seed, r2v, rho, edge=np.nan):
            rows.append(dict(assay=assay, rep=rep, conv=conv, fold_seed=seed, r2=r2v,
                             spearman=rho, edge=edge))

        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        G = np.random.default_rng(zlib.crc32(assay.encode())).normal(
            scale=1.0 / np.sqrt(Z.shape[1]), size=W_enc.shape).astype(np.float32)
        R = np.maximum((Z - b_dec) @ G, 0.0).astype(np.float32)
        del G
        for s in (12, 13):
            for rep, X in (("zscored", Z), ("rand_proj", R)):
                for r in m.run(X, y, F[s], m.NESTED_POOL, "random"):
                    add(rep, r["conv"], s, r["r2"], r["spearman"], r["edge"])
        del R
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z, E
        gc.collect()
        for which in ("all", "rare"):
            add("preact", f"testclip_{which}", 11, *run_testclip(P, y, F[11], which))
        for conv in ("z", "floor0.25", "center"):
            add("global_thresh_fold", conv, 11,
                *run_perfold(P, y, F[11], global_thresh_fold, conv, m.GRID))
            add("pca_64_fold", conv, 11, *run_perfold(P, y, F[11], pca_fold, conv, m.GRID))
        rk = build_arm("random_k", P, np.random.default_rng(7))
        cols = np.random.default_rng(7).choice(P.shape[1], 64, replace=False)
        fixed = np.zeros_like(P)
        fixed[:, cols] = P[:, cols]
        for conv in ("z", "floor0.25", "center"):
            add("random_k_wide", conv, 11,
                *run_perfold(rk, y, F[11], lambda X, tr: X, conv, WIDE))
            add("fixed64_wide", conv, 11,
                *run_perfold(fixed, y, F[11], lambda X, tr: X, conv, WIDE))
        del rk, fixed
        mech = mechanism(P, y, F[11])
        rows.append(dict(assay=assay, rep="mechanism", conv="z", fold_seed=11, **mech))
        del P
        gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} n={n} done", flush=True)


if __name__ == "__main__":
    main()
