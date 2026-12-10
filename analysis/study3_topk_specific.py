#!/usr/bin/env python3
"""Is top-k doing something specific, or would any dimension reduction do?

The prior-art check reduced this study to one contribution: the decomposition showing that
the learned encoding costs and the top-k step recovers. That makes the present question
decisive rather than supporting. If top-k merely stands in for regularization that a
larger ridge penalty would supply, or for any rank reduction, then the finding is that a
16,384-wide pre-activation matrix is badly conditioned, which is neither surprising nor
worth a paper.

Every arm is applied to the *same* pre-activation matrix, so the representation is held
fixed and only the reduction differs.

    preact          all 16,384 features, penalty tuned over the published grid
    preact_wide     the same, with the penalty grid extended by four orders of
                    magnitude. If insufficient shrinkage is the whole story, this
                    closes the gap and top-k has no separate role.
    topk            the 64 largest per variant, which is the released representation
    random_k        64 entries per variant chosen at random rather than by magnitude,
                    matching the sparsity exactly and discarding only the selection rule
    global_thresh   a single threshold across the matrix, keeping the same total number
                    of nonzeros as top-k but choosing them globally rather than per row
    pca_64          the full matrix projected onto its leading 64 components, matching
                    the rank rather than the sparsity

The comparisons answer different objections. preact_wide asks whether this is a penalty
problem. random_k asks whether magnitude matters or only sparsity. global_thresh asks
whether the per-variant adaptivity matters. pca_64 asks whether a dense reduction of the
same rank does as well.

Prediction, recorded before running: if top-k is specific, it beats random_k and
global_thresh clearly, and preact_wide does not close the gap. If preact_wide closes the
gap, the claim collapses to under-regularization and the paper says so.

Output: outputs/study3_topk_specific.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from run_single_pass_evaluation import ALPHA_GRID, RidgePath
from scaleup_analyze import load_sae_weights

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
WIDE_GRID = list(ALPHA_GRID) + [1e6, 1e7, 1e8, 1e9]
K = 64


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else np.nan


def fit_r2(X, y, folds, seed, grid=ALPHA_GRID):
    rng = np.random.default_rng(seed)
    n = len(y)
    assign = rng.permutation(n) % folds
    pred = np.zeros(n)
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.85 * len(rest)))
        tr, va = rest[:cut], rest[cut:]
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        live = sd > 0
        if live.sum() < 2:
            return np.nan
        Z = np.ascontiguousarray(((X[:, live] - mu[live]) / sd[live]).astype(np.float64))
        path = RidgePath(Z[tr])
        c = float(y[tr].mean())
        best = None
        for a in grid:
            w = path.coef(y[tr] - c, a)
            s = r2(y[va], Z[va] @ w + c)
            if best is None or s > best[0]:
                best = (s, w)
        pred[te] = Z[te] @ best[1] + c
        del Z, path
        gc.collect()
    return r2(y, pred)


def build_arm(name, P, rng):
    """One reduction of the pre-activation matrix, built on demand.

    Built one at a time rather than all together: three 16,384-wide copies alongside the
    source exhausted memory in the earlier diagnostic, and the caller drops each arm
    before asking for the next.
    """
    n, d = P.shape
    if name == "topk":
        idx = np.argpartition(-P, K, axis=1)[:, :K]
        T = np.zeros_like(P)
        np.put_along_axis(T, idx, np.take_along_axis(P, idx, axis=1), axis=1)
        return T

    if name == "random_k":
        # Same number of nonzeros per row, selected at random rather than by magnitude.
        R = np.zeros_like(P)
        cols = np.argsort(rng.random((n, d)), axis=1)[:, :K]
        np.put_along_axis(R, cols, np.take_along_axis(P, cols, axis=1), axis=1)
        return R

    if name == "global_thresh":
        # Same total nonzeros, chosen by one threshold instead of per row.
        keep = n * K
        flat = P.reshape(-1)
        thr = np.partition(flat, -keep)[-keep] if keep < flat.size else -np.inf
        return np.where(P >= thr, P, 0.0).astype(np.float32)

    raise ValueError(name)


def pca_reduce(P, rank, seed=0):
    """Leading components of the pre-activation matrix, a dense rank-matched control."""
    Pc = P - P.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    # Randomized range finder; exact SVD of a 16,384-wide matrix is unnecessary here.
    G = rng.normal(size=(P.shape[1], rank + 10)).astype(np.float32)
    Y = Pc @ G
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Pc
    Ub, s, _ = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub[:, :rank]) * s[:rank]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-assays", type=int, default=30,
                    help="stratified subset; the full set is run once the arms are set")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    W_enc, b_dec = load_sae_weights()
    meta = pd.read_csv(args.out_dir / "scaleup_assays.csv")
    store = args.out_dir / "scaleup_stores"
    have = [a for a in meta.assay if (store / f"{a}.pt").exists()]
    meta = meta[meta.assay.isin(have)].sort_values("coverage")
    take = meta.iloc[np.linspace(0, len(meta) - 1, min(args.n_assays, len(meta)),
                                 dtype=int)]

    rows = []
    for assay in take.assay:
        d = torch.load(store / f"{assay}.pt", map_location="cpu", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        ok = np.isfinite(y) & np.isfinite(E).all(axis=1)
        E, y = E[ok], y[ok]
        if len(y) < 200 or y.std() == 0:
            del d, E
            gc.collect()
            continue

        mu = E.mean(axis=1, keepdims=True)
        sd = E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z
        gc.collect()

        got = {"dense": fit_r2(E, y, args.folds, 11)}
        got["preact"] = fit_r2(P, y, args.folds, 11)
        got["preact_wide"] = fit_r2(P, y, args.folds, 11, grid=WIDE_GRID)
        for name in ("topk", "random_k", "global_thresh"):
            A = build_arm(name, P, np.random.default_rng(7))
            got[name] = fit_r2(A, y, args.folds, 11)
            del A
            gc.collect()
        C = pca_reduce(P, K)
        got["pca_64"] = fit_r2(C, y, args.folds, 11)
        del C
        gc.collect()

        rows.append(dict(assay=assay, n=len(y),
                         coverage=float(take.set_index("assay").loc[assay, "coverage"]),
                         **got))
        print(f"  {assay[:38]:38s} dense={got['dense']:+.3f} preact={got['preact']:+.3f} "
              f"wide={got['preact_wide']:+.3f} topk={got['topk']:+.3f} "
              f"randk={got['random_k']:+.3f} glob={got['global_thresh']:+.3f} "
              f"pca={got['pca_64']:+.3f}", flush=True)
        del d, E, P
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "study3_topk_specific.csv", index=False)
    if len(r) < 5:
        print("\ntoo few assays completed")
        return

    summarize(r)


def protein_of(assay: str) -> str:
    return "_".join(assay.split("_")[:2])


def clustered_median_ci(values, groups, reps=10000, seed=0):
    """Percentile interval on the median, resampling whole proteins.

    Two departures from the obvious choice, both forced by the data. The statistic is the
    median rather than the mean because pre-activation R^2 reaches -15,335 on one assay,
    and a mean there reports the outlier rather than the effect. The resampling unit is the
    protein because eight of the 73 proteins contribute two or three assays each.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    by = {u: v[g == u] for u in uniq}
    out = [np.median(np.concatenate([by[u] for u in rng.choice(uniq, len(uniq),
                                                               replace=True)]))
           for _ in range(reps)]
    return tuple(np.percentile(out, [2.5, 97.5]))


def summarize(r):
    """Report medians and exact sign tests, never means and t-tests.

    An earlier version of this summary applied a one-sample t-test to paired differences
    containing R^2 = -15,335, and reported `topk - preact = +321.021, p=0.159`. Both the
    estimate and the test were meaningless: the estimate tracked one pathological assay and
    the t-test assumed a normality those values destroy. Only the direction is robust here,
    so the direction is what is tested.
    """
    prot = r.assay.map(protein_of).values
    print("\n" + "=" * 78)
    print(f"Is top-k specific, or would any reduction do?   n={len(r)} assays, "
          f"{len(set(prot))} proteins\n")
    cols = ["dense", "preact", "preact_wide", "topk", "random_k",
            "global_thresh", "pca_64"]
    print("Median held-out R^2")
    for c in cols:
        print(f"  {c:14s} {r[c].median():+.3f}")

    print("\nPaired against top-k, median difference and exact sign test\n")
    for c in ["preact", "preact_wide", "random_k", "global_thresh", "pca_64"]:
        dlt = (r.topk - r[c]).dropna()
        if len(dlt) < 3:
            continue
        w = int((dlt > 0).sum())
        p = stats.binomtest(w, len(dlt), 0.5).pvalue
        lo, hi = clustered_median_ci(dlt.values, prot[dlt.index])
        print(f"  topk - {c:14s} {dlt.median():+.3f}  [{lo:+.3f}, {hi:+.3f}]  "
              f"wins {w:2d}/{len(dlt)}  p={p:.3g}")

    wide = (r.topk - r.preact_wide).dropna()
    moved = (r.preact_wide - r.preact).median()
    print("\nVerdict on the under-regularization objection:")
    print(f"  extending the penalty grid moves pre-activations by {moved:+.3f} (median)")
    w = int((wide > 0).sum())
    p = stats.binomtest(w, len(wide), 0.5).pvalue
    if wide.median() > 0:
        print(f"  top-k still ahead of the wide-grid fit by {wide.median():+.3f} "
              f"on {w}/{len(wide)} assays (p={p:.3g})")
    else:
        print(f"  the wide grid closes the gap ({wide.median():+.3f}); "
              f"the claim is under-regularization")
    print("\nwrote study3_topk_specific.csv")


if __name__ == "__main__":
    main()
