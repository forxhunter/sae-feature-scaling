#!/usr/bin/env python3
"""Is the variance-floored sparse representation equivalent to its dense source?

A non-significant difference is not equivalence. This study already withdrew one equivalence
claim for exactly that confusion: two one-sided tests over 20 splits declared four libraries
equivalent, but the splits resampled one library rather than replicating it, and the claim
did not survive resampling whole residues. The scale-fair result -- the floored
pre-activations sit 0.021 behind dense at p=0.101 -- invites the same mistake, so it gets the
same treatment: an explicit equivalence test against a margin fixed before the test is run.

THE MARGIN IS NOT ASSERTED. It is derived from a comparison the manuscript already reports:
the layer-60 and final-layer dense representations. Both are dense read-outs of the same
model that a practitioner would use interchangeably, and their held-out R^2 differs by a
median of about 0.02 across the eight library-objective pairs. A difference no larger than
that is therefore of no practical consequence, by the paper's own evidence rather than by
stipulation. The margin is computed here from `prediction_quality.csv` rather than typed in,
so it cannot drift away from the value the manuscript reports.

Equivalence is declared only if a protein-clustered bootstrap interval on the median paired
difference lies entirely inside the margin. The median is used because one arm reaches
R^2 = -15,335; proteins are the resampling unit because eight contribute several assays.

Output: outputs/study8_equivalence.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def derive_margin(out_dir: Path) -> float:
    """Median |layer-60 - final-layer| gap among the dense controls."""
    q = pd.read_csv(out_dir / "prediction_quality.csv")
    piv = q.pivot_table(index=["dataset", "objective"], columns="representation",
                        values="test_r2")
    return float((piv["dense_l60"] - piv["dense"]).abs().median())


def clustered_median_ci(values, groups, reps=10000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    by = {u: v[g == u] for u in uniq}
    out = [np.median(np.concatenate([by[u] for u in rng.choice(uniq, len(uniq),
                                                               replace=True)]))
           for _ in range(reps)]
    return tuple(np.percentile(out, [2.5, 97.5]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    margin = derive_margin(args.out_dir)
    print(f"Margin derived from the depth control: {margin:.4f} in held-out R^2")
    print("(median |layer-60 minus final-layer| gap over eight library-objective pairs)\n")

    d = pd.read_csv(args.out_dir / "study7_stages_fair.csv")
    rows = []
    print(f"{'sparse arm':16s} {'median':>8s} {'95% CI':>20s} {'p(diff)':>9s}  verdict")
    for arm in ("preact_floor", "topk_floor", "preact_z", "topk_z"):
        dl = (d.dense - d[arm]).dropna()
        med = float(dl.median())
        lo, hi = clustered_median_ci(dl.values, d.protein.values[dl.index])
        w = int((dl > 0).sum())
        p = stats.binomtest(w, len(dl), 0.5).pvalue
        equivalent = (lo > -margin) and (hi < margin)
        verdict = "EQUIVALENT" if equivalent else "not equivalent"
        rows.append(dict(arm=arm, median=med, ci_lo=lo, ci_hi=hi, n=len(dl),
                         dense_ahead=w, p_difference=p, margin=margin,
                         equivalent=equivalent))
        print(f"{arm:16s} {med:+8.3f} [{lo:+7.3f}, {hi:+7.3f}] {p:9.3g}  {verdict}")

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "study8_equivalence.csv", index=False)

    best = r.loc[r["median"].abs().idxmin()]
    print("\n" + "=" * 72)
    print("Reading\n")
    if not r.equivalent.any():
        print("  No arm is equivalent to the dense control within the derived margin.")
        print(f"  The closest, {best.arm}, has a median gap of {best['median']:+.3f} with an")
        print(f"  interval reaching {best.ci_hi:+.3f}, which exceeds the margin of "
              f"{margin:.3f}.")
        print("\n  The defensible statement is therefore that the difference is small and")
        print("  not statistically detectable at n=84, NOT that the representations have")
        print("  been shown equivalent. Both halves belong in the paper: a bounded")
        print("  non-significant difference is informative, and calling it equivalence")
        print("  would repeat the error this study already withdrew once.")
    else:
        print("  Equivalence holds within the derived margin for: "
              + ", ".join(r[r.equivalent].arm))
    print("\nwrote study8_equivalence.csv")


if __name__ == "__main__":
    main()
