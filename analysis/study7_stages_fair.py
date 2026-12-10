#!/usr/bin/env python3
"""The encoder decomposition, recomputed so that the scaling is fair to every arm.

The published decomposition standardizes every feature by its training standard deviation.
That is harmless for a 2,560-dimensional dense representation, where every column is well
populated, and pathological for a 16,384-dimensional sparse one, where a median of ~9,800
live columns includes ~2,000 active on under 1% of variants with standard deviations near
1e-06. Dividing by such a value multiplies the column by ~1e05 and hands the estimator
amplified noise. The reported "encode cost" therefore measures an interaction between the
encoder's output sparsity and our own preprocessing, not a property of the encoder.

This script recomputes every stage under one protocol and one fold assignment, with the
sparse arms scaled two ways, so the published and the scale-fair decompositions come from
the same run and cannot drift apart:

    dense         layer-60 activations, 2,560 dims
    zscored       the per-token standardized input the encoder actually receives
    rand_proj     a random Gaussian matrix of the encoder's exact shape, then ReLU
    preact_z      encoder pre-activations, per-feature z-scored   (as published)
    preact_floor  the same, with the divisor clipped below at a training quantile
    topk_z        top-64, per-feature z-scored                    (as published)
    topk_floor    the same, variance-floored

Two questions, and the second was not asked before.

1. How large is the encode-stage cost once the scaling is fair? The 30-assay probe put the
   published median at +0.52 and the floored median at +0.006, so this is expected to shrink
   by an order of magnitude or more.

2. Does the "the cost is in the learned weights" claim survive? That claim rests on the
   random projection being free while the learned encoder is not. But rectifying a random
   Gaussian projection leaves roughly half of each column nonzero, so `rand_proj` has no
   rarely-active columns and never suffers the pathology, whereas the learned encoder does.
   The comparison may therefore have been detecting the rare-feature pathology rather than
   anything about learned weights. Prediction recorded before running: under the variance
   floor, `preact_floor` and `rand_proj` will be close, and if they are, the learned-weights
   claim has to be withdrawn.

Output: outputs/study7_stages_fair.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scaleup_analyze import load_sae_weights
from study6_conditioning import fit_r2, r2, topk_matrix, diagnostics

HERE = Path(__file__).resolve().parent
K = 64


def protein_of(assay: str) -> str:
    """ProteinGym assay identifiers begin with the protein and organism."""
    return "_".join(assay.split("_")[:2])


def clustered_ci(values, groups, reps=10000, seed=0):
    """Percentile bootstrap resampling whole proteins, not assays.

    Eight of the 84 proteins contribute two or three assays, so assays are not independent.
    Resampling proteins keeps an entire protein's assays together.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    by = {u: v[g == u] for u in uniq}
    out = []
    for _ in range(reps):
        pick = rng.choice(uniq, len(uniq), replace=True)
        out.append(np.concatenate([by[u] for u in pick]).mean())
    return tuple(np.percentile(out, [2.5, 97.5]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-assays", type=int, default=84)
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
        n = len(y)

        got = {"dense": fit_r2(E, y, args.folds, 11)}
        mu, sd = E.mean(axis=1, keepdims=True), E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        del E
        gc.collect()
        got["zscored"] = fit_r2(Z, y, args.folds, 11)

        # Random projection of the encoder's exact shape, seeded per assay so the control is
        # reproducible but not shared across assays.
        rng = np.random.default_rng(abs(hash(assay)) % (2**31))
        G = rng.normal(scale=1.0 / np.sqrt(Z.shape[1]),
                       size=W_enc.shape).astype(np.float32)
        R = np.maximum((Z - b_dec) @ G, 0.0).astype(np.float32)
        got["rand_proj"] = fit_r2(R, y, args.folds, 11)
        dR = diagnostics(R, n)
        del G, R
        gc.collect()

        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z
        gc.collect()
        got["preact_z"] = fit_r2(P, y, args.folds, 11)
        got["preact_floor"] = fit_r2(P, y, args.folds, 11, mode="sd_floor")
        dP = diagnostics(P, n)

        T = topk_matrix(P, K)
        del P
        gc.collect()
        got["topk_z"] = fit_r2(T, y, args.folds, 11)
        got["topk_floor"] = fit_r2(T, y, args.folds, 11, mode="sd_floor")
        dT = diagnostics(T, n)
        del T
        gc.collect()

        rows.append(dict(assay=assay, protein=protein_of(assay), n=n, **got,
                         **{f"R_{k}": v for k, v in dR.items()},
                         **{f"P_{k}": v for k, v in dP.items()},
                         **{f"T_{k}": v for k, v in dT.items()}))
        print(f"  {assay[:30]:30s} dense={got['dense']:+.3f} rand={got['rand_proj']:+.3f} "
              f"preact_z={got['preact_z']:+.3f} preact_fl={got['preact_floor']:+.3f} "
              f"topk_z={got['topk_z']:+.3f} topk_fl={got['topk_floor']:+.3f}", flush=True)
        del d
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "study7_stages_fair.csv", index=False)
    if len(r) < 5:
        print("\ntoo few assays completed")
        return

    print("\n" + "=" * 76)
    print(f"Median held-out R^2 over {len(r)} assays "
          f"({r.protein.nunique()} distinct proteins)\n")
    for a in ("dense", "zscored", "rand_proj", "preact_z", "preact_floor",
              "topk_z", "topk_floor"):
        print(f"  {a:14s} {r[a].median():+.3f}")

    print("\n" + "=" * 76)
    print("Stage decomposition, published scaling against scale-fair\n")
    print(f"  {'step':26s} {'published':>10s} {'scale-fair':>11s}")
    steps = [("per-token standardization", r.dense - r.zscored, r.dense - r.zscored),
             ("encode and rectify", r.zscored - r.preact_z, r.zscored - r.preact_floor),
             ("top-k sparsify", r.preact_z - r.topk_z, r.preact_floor - r.topk_floor)]
    for name, pub, fair in steps:
        print(f"  {name:26s} {pub.median():+10.3f} {fair.median():+11.3f}")
    print(f"  {'net penalty vs dense':26s} {(r.dense - r.topk_z).median():+10.3f} "
          f"{(r.dense - r.topk_floor).median():+11.3f}")

    print("\n" + "=" * 76)
    print("Paired against the layer-60 dense control (positive = dense ahead)\n")
    for a in ("zscored", "rand_proj", "preact_z", "preact_floor", "topk_z", "topk_floor"):
        dl = (r.dense - r[a]).dropna()
        w = int((dl > 0).sum())
        p = stats.binomtest(w, len(dl), 0.5).pvalue
        lo, hi = clustered_ci(dl.values, r.protein.values[dl.index])
        print(f"  dense - {a:13s} median {dl.median():+.3f}  dense ahead {w:2d}/{len(dl)}"
              f"  p={p:.3g}  protein-clustered CI [{lo:+.3f}, {hi:+.3f}]")

    print("\n" + "=" * 76)
    print("Does the learned-weights claim survive a fair scaling?\n")
    for tag, a in (("published  ", "preact_z"), ("scale-fair ", "preact_floor")):
        dl = (r.rand_proj - r[a]).dropna()
        w = int((dl > 0).sum())
        p = stats.binomtest(w, len(dl), 0.5).pvalue
        print(f"  {tag} random projection - learned  median {dl.median():+.3f}   "
              f"random ahead {w}/{len(dl)}   p={p:.3g}")
    print("\n  If the scale-fair row is small and non-significant, the claim that the cost")
    print("  lies in the learned weights was an artifact of the random projection having")
    print("  no rarely-active columns, and must be withdrawn.")

    print("\n" + "=" * 76)
    print("Design diagnostics, median over assays\n")
    print(f"  {'':16s} {'live':>8s} {'rare<1%':>9s} {'min sd':>10s}")
    for tag, pre in (("random proj", "R"), ("pre-activations", "P"), ("top-k", "T")):
        print(f"  {tag:16s} {r[f'{pre}_live'].median():8.0f} "
              f"{r[f'{pre}_rare'].median():9.0f} {r[f'{pre}_min_sd'].median():10.2e}")
    print("\nwrote study7_stages_fair.csv")


if __name__ == "__main__":
    main()
