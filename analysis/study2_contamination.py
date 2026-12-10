#!/usr/bin/env python3
"""Does the residue predictor track biology, or does it track assay disagreement?

Earlier work showed that a residue's tradeoff score, the correlation between two
objectives across the substitutions measured there, is predictable from the parent
sequence and transfers to unseen proteins. That looked like a useful capability: flag the
residues where two properties will conflict before running an assay.

Study 1 then removed the biological reading. Two assays of the *same* property disagree
at particular residues as much as two different properties do, so the score measures
position-specific assay disagreement and cannot be attributed to a stability-function
tradeoff.

That leaves the predictability itself unexplained and possibly still useful, but it also
raises a sharp test. If the predictor is capturing biology, it should predict the
disagreement between two *different* properties better than the disagreement between two
measurements of the *same* property, since only the former has biology to capture. If it
predicts both equally, it is modelling which residues are sensitive to how an experiment
is run, which is a different and more modest claim.

Targets come from the full ProteinGym assays rather than the subsampled manifests, so the
residue score is estimated from every measured substitution. Features are the layer-60
activations already extracted, averaged per residue. Residues are held out, never
variants, and the same feature set and fold construction are used for both pair types so
the only difference is what is being predicted.

Output: outputs/study2_contamination.csv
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
from study1_locality import load_assay

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
FOLDS = 5
MIN_PER = 8
N_SHUFFLE = 20


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else np.nan


def block_folds(n, folds):
    """Contiguous sequence blocks, not random residues.

    Residues arrive in position order, and neighbours share both their layer-60 features
    and their disagreement scores. Random folds therefore place correlated neighbours on
    both sides of a split, which leaks: one shuffled-target control on Q53Z42 returned
    +0.286 instead of the zero a shuffle must give. Contiguous blocks keep each
    neighbourhood entirely inside one fold, so a shuffled target has nothing to exploit.
    """
    edges = np.linspace(0, n, folds + 1).astype(int)
    assign = np.empty(n, dtype=int)
    for f in range(folds):
        assign[edges[f]:edges[f + 1]] = f
    return assign


def cv_predict(X, y, folds, rng, blocked=True):
    n = len(y)
    assign = block_folds(n, folds) if blocked else rng.permutation(n) % folds
    pred = np.zeros(n)
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.8 * len(rest)))
        tr, va = rest[:cut], rest[cut:]
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        live = sd > 0
        if live.sum() < 2:
            return None
        Z = np.ascontiguousarray(((X[:, live] - mu[live]) / sd[live]).astype(np.float64))
        path = RidgePath(Z[tr])
        c = float(y[tr].mean())
        best = None
        for a in ALPHA_GRID:
            w = path.coef(y[tr] - c, a)
            s = r2(y[va], Z[va] @ w + c)
            if best is None or s > best[0]:
                best = (s, w)
        pred[te] = Z[te] @ best[1] + c
        del Z, path
        gc.collect()
    return pred


def residue_features(store_path, positions):
    """Layer-60 activation averaged over the variants measured at each residue."""
    d = torch.load(store_path, map_location="cpu", weights_only=False)
    E = pd.DataFrame(d["dense"].float().numpy())
    E["p"] = d["positions"]
    agg = E.groupby("p").mean()
    del d, E
    gc.collect()
    idx = [p for p in positions if p in agg.index]
    return np.asarray(agg.loc[idx].to_numpy(), dtype=np.float64), idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    store_dir = args.out_dir / "scaleup_stores"
    have = {p.stem for p in store_dir.glob("*.pt")}
    pairs = pd.read_csv(args.out_dir / "assay_pairs.csv")
    pairs = pairs[pairs.assay_a.isin(have) & pairs.assay_b.isin(have)]

    rows = []
    for _, p in pairs.iterrows():
        a, b = load_assay(p.assay_a), load_assay(p.assay_b)
        m = a.merge(b, on=["mutant", "pos"], suffixes=("_a", "_b"))
        site = {}
        for pos, g in m.groupby("pos"):
            if len(g) < MIN_PER:
                continue
            x, y = g.DMS_score_a.to_numpy(), g.DMS_score_b.to_numpy()
            if x.std() > 0 and y.std() > 0:
                site[pos - 1] = float(np.corrcoef(x, y)[0, 1])   # 0-based
        if len(site) < 25:
            continue

        X, idx = residue_features(store_dir / f"{p.assay_a}.pt", sorted(site))
        if len(idx) < 25:
            continue
        y = np.array([site[i] for i in idx])
        rng = np.random.default_rng(909)
        pred = cv_predict(X, y, FOLDS, rng)
        if pred is None:
            continue
        rho = float(stats.spearmanr(y, pred).statistic)

        # Calibrate against a null distribution rather than a single shuffle. With five
        # contiguous blocks the out-of-fold prediction is near-constant within a block,
        # so one shuffled draw is effectively a five-point correlation and scatters
        # widely; judging leakage from it would be reading noise. Repeating the shuffle
        # gives the spread the live value has to clear.
        null = []
        for s in range(N_SHUFFLE):
            g = np.random.default_rng(910 + s)
            sh = cv_predict(X, g.permutation(y), FOLDS, g)
            if sh is not None:
                null.append(float(stats.spearmanr(y, sh).statistic))
        null = np.asarray(null)
        rho_sh = float(null.mean()) if len(null) else np.nan
        null_sd = float(null.std(ddof=1)) if len(null) > 1 else np.nan
        # One-sided: how often does a null draw reach the observed value?
        p_perm = (float((null >= rho).sum()) + 1) / (len(null) + 1) if len(null) else np.nan

        rows.append(dict(protein=p.protein, pair_type=p.pair_type,
                         confidence=p.confidence, n_residues=len(idx),
                         rho=rho, rho_shuffled=rho_sh, null_sd=null_sd,
                         p_perm=p_perm, test_r2=r2(y, pred)))
        print(f"  {p.protein:16s} {p.pair_type:19s} n={len(idx):4d} "
              f"rho={rho:+.3f}  null {rho_sh:+.3f}+-{null_sd:.3f}  p={p_perm:.3f}",
              flush=True)
        del X
        gc.collect()

    d = pd.DataFrame(rows)
    d.to_csv(args.out_dir / "study2_contamination.csv", index=False)
    if len(d) < 4:
        print("\ntoo few pairs to compare")
        return

    # The null mean must sit near zero for the folds to be clean; the null spread says how
    # large a live value has to be before it means anything. Both are reported, and the
    # count of pairs clearing their own null is what the conclusion rests on.
    print("\n" + "=" * 70)
    print(f"Null calibration over {N_SHUFFLE} shuffles per pair\n")
    print(f"  mean of null means      {d.rho_shuffled.mean():+.3f}")
    print(f"  mean null spread        {d.null_sd.mean():.3f}")
    sig = d[d.p_perm < 0.05]
    print(f"  pairs clearing own null {len(sig)}/{len(d)} at p<0.05")
    if len(sig):
        print()
        print(sig[["protein", "pair_type", "n_residues", "rho", "rho_shuffled",
                   "p_perm"]].round(3).to_string(index=False))

    print("\n" + "=" * 70)
    print("Is residue disagreement equally predictable for both pair types?\n")
    print(d.groupby("pair_type")[["rho", "rho_shuffled", "n_residues"]]
          .agg(["mean", "count"]).round(3).to_string())
    g1 = d[d.pair_type == "different_property"].rho
    g2 = d[d.pair_type == "same_property"].rho
    if len(g1) > 1 and len(g2) > 1:
        u = stats.mannwhitneyu(g1, g2, alternative="greater")
        print(f"\n  different-property {g1.mean():+.3f} (n={len(g1)})")
        print(f"  same-property      {g2.mean():+.3f} (n={len(g2)})")
        print(f"  one-sided p = {u.pvalue:.3f}")
    print("\nEqual predictability means the model is learning which residues are")
    print("sensitive to how an experiment is run, not where two properties conflict.")
    print("\nwrote study2_contamination.csv")


if __name__ == "__main__":
    main()
