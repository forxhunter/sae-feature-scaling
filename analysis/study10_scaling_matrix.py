#!/usr/bin/env python3
"""Every representation under every scaling convention, on random and position-held-out folds.

The stage decomposition (study7) reports two conventions, per-feature z-scoring and a
variance floor at the 25th percentile of nonzero training standard deviations. It leaves four
questions that it cannot answer:

1. How much does the residual sparse-dense gap depend on the floor percentile, measured on
   all 84 assays and with the dense input scaled the same way?
2. What is the gap under each remedy (floor, support filters, centring) for each
   representation, including the released Top-k codes?
3. Is the damage under z-scoring done at fit time or at prediction time? Clipping the
   standardized test values to the training range of each column removes test-time
   inflation and leaves the fit unchanged.
4. Do the conclusions survive folds that hold out whole blocks of positions, so the probe
   cannot interpolate between variants at the same site?

It also selects the convention inside each fold on the validation split ("nested"), the
same way the ridge penalty is selected, so that the residual gap can be quoted without
choosing a floor after seeing test results; and it repeats the matched reductions of
study3 under the floor and under centring.

Protocol (unchanged from study6/study7): five outer folds from a permutation seeded 11; the
last 15% of each training split, in store order, is the validation set for the penalty
(and, for "nested", the convention); the ridge has no intercept on centred features with the
training mean of y added back; R^2 is computed once on the pooled out-of-fold predictions.
Scaling statistics are computed per fold, per representation, on training rows only, after
dropping columns with zero training variance.

Output: outputs/study10/{assay}.csv (long format: scheme, rep, conv, r2)
"""
from __future__ import annotations

import argparse
import gc
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_single_pass_evaluation import ALPHA_GRID
from scaleup_analyze import load_sae_weights
from study3_topk_specific import build_arm, pca_reduce
from study6_conditioning import r2, topk_matrix

HERE = Path(__file__).resolve().parent
K = 64
FLOORS = (0.10, 0.25, 0.50, 0.75)
NESTED_POOL = ("z",) + tuple(f"floor{q:.2f}" for q in FLOORS) + ("center",)


def random_folds(n, folds, seed=11):
    return np.random.default_rng(seed).permutation(n) % folds


def position_folds(positions, folds):
    """Contiguous blocks of sequence positions with roughly equal numbers of variants."""
    pos = np.asarray(positions)
    uniq, counts = np.unique(pos, return_counts=True)
    edges = np.searchsorted(np.cumsum(counts), np.linspace(0, counts.sum(), folds + 1)[1:-1])
    block = np.zeros(len(uniq), dtype=int)
    for e in edges:
        block[e + 1:] += 1
    return block[np.searchsorted(uniq, pos)]


def scale(Xtr_live, conv):
    """Column divisors (or None for 'drop') for one convention, from training rows."""
    sd = Xtr_live.std(axis=0)
    if conv in ("z", "zclip", "zwide") or conv.startswith("sup"):
        return sd
    if conv.startswith("floor"):
        return np.maximum(sd, np.quantile(sd, float(conv[5:])))
    if conv == "center":
        return np.ones_like(sd)
    raise ValueError(conv)


WIDE_GRID = list(ALPHA_GRID) + [1e6, 1e7, 1e8, 1e9]


def fold_fit(X, y, tr, va, te, conv, n_all):
    """Best-on-validation ridge for one convention; returns (val R2, test predictions)."""
    Xtr = X[tr]
    sd = Xtr.std(axis=0)
    live = sd > 0
    if conv.startswith("sup"):
        # Same threshold as study6: a fraction of the assay's variants, counted on training rows.
        live &= (Xtr > 0).sum(axis=0) >= int(np.ceil(float(conv[3:]) / 100 * n_all))
    if live.sum() < 2:
        return -np.inf, np.full(len(te), float(y[tr].mean()))
    mu = Xtr[:, live].mean(axis=0)
    s = scale(Xtr[:, live], conv)
    S = np.ascontiguousarray(((X[:, live] - mu) / s).astype(np.float64))
    if conv == "zclip":
        lo, hi = S[tr].min(axis=0), S[tr].max(axis=0)
        S[va] = np.clip(S[va], lo, hi)
        S[te] = np.clip(S[te], lo, hi)
    A = S[tr]
    c = float(y[tr].mean())
    dual = A.shape[1] > A.shape[0]
    M = A @ A.T if dual else A.T @ A
    ev, U = np.linalg.eigh((M + M.T) / 2.0)
    ev = np.clip(ev, 0.0, None)
    yc = y[tr] - c
    best = None
    for a in (WIDE_GRID if conv == "zwide" else ALPHA_GRID):
        if dual:
            w = A.T @ (U @ ((U.T @ yc) / (ev + a)))
        else:
            w = U @ ((U.T @ (A.T @ yc)) / (ev + a))
        sc = r2(y[va], S[va] @ w + c)
        if best is None or sc > best[0]:
            best = (sc, w)
    out = (best[0], S[te] @ best[1] + c)
    del S, A, M, U
    return out


VAL_MODE = "storage"   # "storage": last 15% of training rows in store order (the original
                       # protocol; stores are ordered by position, so this is a block of
                       # later sites); "random": a seeded random 15% of the training rows.


def run(X, y, assign, convs):
    """Pooled out-of-fold R^2 per convention, plus the nested choice when its pool is run."""
    n = len(y)
    nested = set(NESTED_POOL) <= set(convs)
    folds = int(assign.max()) + 1
    pred = {c: np.zeros(n) for c in convs}
    if nested:
        pred["nested"] = np.zeros(n)
        picks = []
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.85 * len(rest)))
        if VAL_MODE == "random":
            perm = np.random.default_rng(2000 + f).permutation(len(rest))
            tr, va = np.sort(rest[perm[:cut]]), np.sort(rest[perm[cut:]])
        else:
            tr, va = rest[:cut], rest[cut:]
        val = {}
        for c in convs:
            val[c], pred[c][te] = fold_fit(X, y, tr, va, te, c, n)
        if nested:
            pick = max(NESTED_POOL, key=lambda c: val[c])
            pred["nested"][te] = pred[pick][te]
            picks.append(pick)
        gc.collect()
    out = {c: r2(y, p) for c, p in pred.items()}
    return out, (picks if nested else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--assays", nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--val", choices=("storage", "random"), default="storage",
                    help="inner validation split; 'random' is the sensitivity analysis")
    args = ap.parse_args()
    global VAL_MODE
    VAL_MODE = args.val

    W_enc, b_dec = load_sae_weights()
    store = args.out_dir / "scaleup_stores"
    dst = args.out_dir / ("study10" if args.val == "storage" else "study10_rv")
    dst.mkdir(exist_ok=True)
    done = set(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = args.assays or sorted(done)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]

    full = ("z", "zclip") + tuple(f"floor{q:.2f}" for q in FLOORS) + ("center", "sup1", "sup5")
    if args.val == "random":
        full = tuple(c for c in full if c != "sup1")
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = torch.load(store / f"{assay}.pt", map_location="cpu", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        pos = np.asarray(d["positions"])
        ok = np.isfinite(y) & np.isfinite(E).all(axis=1)
        E, y, pos = E[ok], y[ok], pos[ok]
        n = len(y)
        schemes = {"random": random_folds(n, args.folds)}
        if args.val == "storage":
            schemes["position"] = position_folds(pos, args.folds)
        rows = []

        def record(rep, X, convs, extra_schemes=True):
            for sch, assign in schemes.items():
                use = convs if sch == "random" else ("z", "floor0.25", "center") + \
                    tuple(c for c in NESTED_POOL if c not in ("z", "floor0.25", "center"))
                if sch == "position" and not extra_schemes:
                    continue
                res, picks = run(X, y, assign, use)
                for c, v in res.items():
                    rows.append(dict(assay=assay, scheme=sch, rep=rep, conv=c, r2=v,
                                     picks=";".join(picks) if c == "nested" else ""))

        record("dense", E, full)
        mu, sd = E.mean(axis=1, keepdims=True), E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        del E
        record("zscored", Z, full)
        rng = np.random.default_rng(zlib.crc32(assay.encode()))
        G = rng.normal(scale=1.0 / np.sqrt(Z.shape[1]), size=W_enc.shape).astype(np.float32)
        R = np.maximum((Z - b_dec) @ G, 0.0).astype(np.float32)
        del G
        record("rand_proj", R, full)
        if args.val == "storage":
            record("rand_proj_topk", topk_matrix(R, K), ("z", "floor0.25", "center"), False)
        del R
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z
        gc.collect()
        record("preact", P, full)
        record("topk", topk_matrix(P, K), full)
        for arm in (("random_k", "global_thresh") if args.val == "storage" else ()):
            record(arm, build_arm(arm, P, np.random.default_rng(7)),
                   ("z", "floor0.25", "center"), False)
        if args.val == "storage":
            record("pca_64", pca_reduce(P, K), ("z", "floor0.25", "center"), False)
        del P
        gc.collect()

        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} n={n} done", flush=True)


if __name__ == "__main__":
    main()
