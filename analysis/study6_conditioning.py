#!/usr/bin/env python3
"""Why are the encoder's pre-activations so much worse than a random projection?

The scale-up established *that* the learned encoding costs 0.366 in held-out R^2 across 84
assays and that top-k returns 0.278 of it. It did not establish *why*, and the difference
between those two matters: a measurement without a mechanism is incremental, and worse, an
unexamined mechanism can turn out to be an artefact of our own preprocessing.

There is a specific candidate. Counting live columns on DLG4 (n=1494):

    pre-activations   11,138 live, 1,523 active on <1% of variants, min sd 2.8e-06
    top-k             1,449 live,   241 active on <1% of variants, min sd 3.0e-02

Ridge standardizes each feature by its training standard deviation. A column active on a
handful of variants has a minute sd, so standardizing multiplies it by something like 1e5
and hands the estimator a design full of amplified noise. Top-k zeroes those columns
outright, so the `sd > 0` filter removes them before the fit ever sees them. On that reading
the top-k benefit is not about sparsity at all: it is about not dividing by a standard
deviation estimated from four nonzero values.

If so, a filter that simply drops rarely-active features should recover most of the benefit
*without any magnitude cut*, and the paper's advice becomes concrete and cheap.

Arms, all applied to the same pre-activation matrix so only the treatment differs:

    preact          the reference damage, standardized as everywhere else in this study
    min_activity    drop features active on fewer than m of the training variants;
                    no sparsification, no magnitude cut, only a support threshold
    sd_floor        standardize with the divisor clipped below at a training quantile,
                    which keeps every column but refuses to amplify the unstable ones
    center_only     subtract the mean and do not scale at all
    topk            the reference remedy, k=64

Prediction recorded before running: min_activity at a threshold of roughly 1% will recover
most of the gap between `preact` and `topk`, and `sd_floor` will do likewise, because both
target the same quantity. `center_only` should also help but less predictably, since it
leaves the columns on wildly different scales for a single shared penalty.

If none of them helps, the encoder is ill-conditioned for reasons beyond rare features and
the existing claim stands unchanged. That outcome is reported as a bounded negative.

Either way the headline net penalty against the dense control is untouched: that comparison
never involves the pre-activation matrix.

Output: outputs/study6_conditioning.csv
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
K = 64
ACTIVITY = [0.005, 0.01, 0.02, 0.05]
SD_Q = 0.25


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else np.nan


def fit_r2(X, y, folds, seed, mode="standard", keep=None):
    """Held-out R^2, with the standardization varied rather than the matrix.

    `keep` is a boolean column mask applied inside the fold using training rows only, so a
    support threshold never consults held-out variants. `mode` selects how the columns are
    scaled: the usual per-feature z-score, a z-score whose divisor is clipped below, or
    centring with no scaling at all.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    assign = rng.permutation(n) % folds
    pred = np.zeros(n)
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.85 * len(rest)))
        tr, va = rest[:cut], rest[cut:]

        sd = X[tr].std(axis=0)
        live = sd > 0
        if keep is not None:
            # Support measured on training rows only.
            live = live & (( X[tr] > 0).sum(axis=0) >= keep)
        if live.sum() < 2:
            return np.nan
        mu = X[tr][:, live].mean(axis=0)
        s = sd[live]
        if mode == "sd_floor":
            s = np.maximum(s, np.quantile(s, SD_Q))
        elif mode == "center_only":
            s = np.ones_like(s)
        Z = np.ascontiguousarray(((X[:, live] - mu) / s).astype(np.float64))
        path = RidgePath(Z[tr])
        c = float(y[tr].mean())
        best = None
        for a in ALPHA_GRID:
            w = path.coef(y[tr] - c, a)
            sc = r2(y[va], Z[va] @ w + c)
            if best is None or sc > best[0]:
                best = (sc, w)
        pred[te] = Z[te] @ best[1] + c
        del Z, path
        gc.collect()
    return r2(y, pred)


def diagnostics(M, n):
    """Design characteristics that the mechanism predicts should differ between arms."""
    sd = M.std(axis=0)
    live = sd > 0
    act = (M > 0).sum(axis=0)
    return dict(live=int(live.sum()),
                rare=int((live & (act < 0.01 * n)).sum()),
                min_sd=float(sd[live].min()) if live.any() else np.nan,
                med_sd=float(np.median(sd[live])) if live.any() else np.nan)


def topk_matrix(P, k):
    idx = np.argpartition(-P, k, axis=1)[:, :k]
    T = np.zeros_like(P)
    np.put_along_axis(T, idx, np.take_along_axis(P, idx, axis=1), axis=1)
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-assays", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    # The activity threshold is a tunable, and reporting the best of several against the
    # same held-out score is the selection bias that inverted the k sweep. The confirmatory
    # run therefore fixes a single pre-specified threshold, and leans on `sd_floor` and
    # `center_only`, which have nothing to select over at all.
    ap.add_argument("--activity", type=float, nargs="+", default=list(ACTIVITY))
    ap.add_argument("--out-name", default="study6_conditioning")
    args = ap.parse_args()
    activity = list(args.activity)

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
        n = len(y)

        dense = fit_r2(E, y, args.folds, 11)
        mu, sd = E.mean(axis=1, keepdims=True), E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z, E
        gc.collect()

        got = {"dense": dense, "preact": fit_r2(P, y, args.folds, 11)}
        for m in activity:
            got[f"act{m}"] = fit_r2(P, y, args.folds, 11, keep=int(np.ceil(m * n)))
        got["sd_floor"] = fit_r2(P, y, args.folds, 11, mode="sd_floor")
        got["center_only"] = fit_r2(P, y, args.folds, 11, mode="center_only")
        T = topk_matrix(P, K)
        got["topk"] = fit_r2(T, y, args.folds, 11)

        dP, dT = diagnostics(P, n), diagnostics(T, n)
        rows.append(dict(assay=assay, n=n, **got,
                         **{f"P_{k}": v for k, v in dP.items()},
                         **{f"T_{k}": v for k, v in dT.items()}))
        best_act = max(activity, key=lambda m: got[f"act{m}"] if
                       np.isfinite(got[f"act{m}"]) else -np.inf)
        print(f"  {assay[:30]:30s} dense={dense:+.3f} preact={got['preact']:+.3f} "
              f"act={got[f'act{best_act}']:+.3f} sdfl={got['sd_floor']:+.3f} "
              f"cent={got['center_only']:+.3f} topk={got['topk']:+.3f}", flush=True)
        del d, P, T
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / f"{args.out_name}.csv", index=False)
    if len(r) < 5:
        print("\ntoo few assays completed")
        return

    arms = ["preact"] + [f"act{m}" for m in activity] + ["sd_floor", "center_only", "topk"]
    print("\n" + "=" * 74)
    print(f"Median held-out R^2 over {len(r)} assays\n")
    print(f"  {'dense':14s} {r.dense.median():+.3f}")
    for a in arms:
        print(f"  {a:14s} {r[a].median():+.3f}")

    # The quantity of interest: how much of the preact-to-topk gap each fix recovers.
    span = (r.topk - r.preact)
    print("\n" + "=" * 74)
    print("Share of the pre-activation-to-top-k gap recovered, without sparsifying\n")
    for a in [f"act{m}" for m in activity] + ["sd_floor", "center_only"]:
        rec = ((r[a] - r.preact) / span.replace(0, np.nan)).replace(
            [np.inf, -np.inf], np.nan).dropna()
        beat = int((r[a] > r.preact).sum())
        p = stats.binomtest(beat, len(r), 0.5).pvalue
        print(f"  {a:14s} median recovered {rec.median():+6.1%}   "
              f"beats preact on {beat}/{len(r)}  p={p:.2g}")

    print("\nAgainst top-k directly (positive means top-k still ahead)\n")
    for a in [f"act{m}" for m in activity] + ["sd_floor", "center_only"]:
        dl = (r.topk - r[a]).dropna()
        w = int((dl > 0).sum())
        p = stats.binomtest(w, len(dl), 0.5).pvalue
        print(f"  topk - {a:12s} median {dl.median():+.3f}   "
              f"top-k ahead on {w}/{len(dl)}  p={p:.2g}")

    print("\n" + "=" * 74)
    print("Design diagnostics, median over assays\n")
    print(f"  live columns      preact {r.P_live.median():8.0f}   top-k {r.T_live.median():8.0f}")
    print(f"  rare (<1% active) preact {r.P_rare.median():8.0f}   top-k {r.T_rare.median():8.0f}")
    print(f"  min live sd       preact {r.P_min_sd.median():8.2e}   top-k {r.T_min_sd.median():8.2e}")
    print(f"  median live sd    preact {r.P_med_sd.median():8.2e}   top-k {r.T_med_sd.median():8.2e}")
    print(f"\nwrote {args.out_name}.csv")


if __name__ == "__main__":
    main()
