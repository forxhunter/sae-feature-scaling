#!/usr/bin/env python3
"""Two sensitivity analyses on how the 84 assays were chosen and encoded.

(1) Representativeness. Are the stratified-sample medians representative of ProteinGym?

The 84 assays were not drawn at random. `scaleup_select_assays.py` takes every assay below
0.75 positional coverage and a random 40 of the 156 at or above it, because 156 of the
candidates sit in that dense band and a random draw would reproduce the imbalance the
stratification exists to break.

That design makes the inclusion probability known, so the sample can be reweighted back to
the candidate pool without re-running anything on a GPU. Each low-coverage assay stands for
itself; each high-coverage assay stands for 156/40 = 3.9 of them. Comparing the weighted
estimate against the unweighted one answers the question directly: if the two agree, the
stratification did not manufacture the result.

(2) Window truncation. ESMC was run with a 1,024-token window, so nine constructs longer
than that were truncated around the mutated residue. Splitting the assays on that flag
tests whether the truncated ones behave differently. Length and truncation are confounded
here -- only long constructs are truncated -- so a difference cannot be attributed to the
window alone.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
BAND = 0.75


def weighted_median(values, weights):
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w) - 0.5 * w
    return float(np.interp(0.5 * w.sum(), cum, v))


def weighted_cluster_ci(values, weights, groups, reps=10000, seed=0):
    """Percentile bootstrap resampling whole proteins, carrying each assay's weight."""
    rng = np.random.default_rng(seed)
    v, w, g = map(np.asarray, (values, weights, groups))
    uniq = np.unique(g)
    by = {u: (v[g == u], w[g == u]) for u in uniq}
    draws = []
    for _ in range(reps):
        pick = rng.choice(uniq, len(uniq), replace=True)
        vv = np.concatenate([by[u][0] for u in pick])
        ww = np.concatenate([by[u][1] for u in pick])
        draws.append(weighted_median(vv, ww))
    return tuple(np.percentile(draws, [2.5, 97.5]))


def main() -> None:
    r = pd.read_csv(OUT / "study7_stages_fair.csv")
    meta = pd.read_csv(OUT / "scaleup_assays.csv")[["assay", "coverage"]]
    r = r.merge(meta, on="assay", how="left")
    assert r.coverage.notna().all(), "an analysed assay is missing from the selection table"

    n_hi_pool = 156                       # dense-band candidates, from the selection script
    n_hi_taken = int((meta.coverage >= BAND).sum())
    r["weight"] = np.where(r.coverage >= BAND, n_hi_pool / n_hi_taken, 1.0)

    lo, hi = (r.coverage < BAND).sum(), (r.coverage >= BAND).sum()
    print(f"analysed assays: {len(r)}   low-coverage {lo} (weight 1.00)   "
          f"high-coverage {hi} (weight {n_hi_pool / n_hi_taken:.2f})")
    print(f"represented pool: {lo + n_hi_pool} assays\n")

    steps = {
        "standardization":        r.dense - r.zscored,
        "encode, z-scored":       r.zscored - r.preact_z,
        "encode, variance floor": r.zscored - r.preact_floor,
        "top-k, z-scored":        r.preact_z - r.topk_z,
        "top-k, variance floor":  r.preact_floor - r.topk_floor,
        "net penalty, z-scored":  r.dense - r.topk_z,
        "net penalty, floored":   r.dense - r.topk_floor,
    }
    rows = []
    print(f"  {'quantity':24s} {'unweighted':>11s} {'weighted':>9s} {'weighted 95% CI':>22s}")
    for name, s in steps.items():
        d = s.dropna()
        u = float(d.median())
        wmed = weighted_median(d.values, r.weight.values[d.index])
        ci = weighted_cluster_ci(d.values, r.weight.values[d.index], r.protein.values[d.index])
        # Written unrounded. The manuscript prints three decimals, and rounding the
        # released value to four first changes what the third decimal should be: a
        # ci_low of 0.00649 becomes 0.0065, which reads as 0.007 rather than 0.006.
        rows.append(dict(quantity=name, unweighted_median=u,
                         weighted_median=wmed,
                         ci_low=ci[0], ci_high=ci[1],
                         shift=wmed - u))
        print(f"  {name:24s} {u:+11.3f} {wmed:+9.3f}   [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    # ---- window truncation -------------------------------------------------------
    full = pd.read_csv(OUT / "scaleup_assays.csv")[["assay", "over_window", "length"]]
    r = r.merge(full, on="assay", how="left")
    print(f"\n{'-' * 76}\nWindow truncation: {int(r.over_window.sum())} of {len(r)} "
          f"constructs exceed the 1,024-token window\n")
    print(f"  {'quantity':24s} {'within':>9s} {'truncated':>10s} {'Mann-Whitney p':>15s}")
    for name, s_ in steps.items():
        d = s_.dropna()
        a_ = d[~r.over_window.loc[d.index].astype(bool)]
        b_ = d[r.over_window.loc[d.index].astype(bool)]
        pv = stats.mannwhitneyu(a_, b_).pvalue
        rows.append(dict(quantity=f"{name} [within window]",
                         unweighted_median=float(a_.median()),
                         weighted_median=None, ci_low=None, ci_high=None, shift=None))
        rows.append(dict(quantity=f"{name} [truncated]",
                         unweighted_median=float(b_.median()),
                         weighted_median=None, ci_low=None, ci_high=None,
                         shift=None, mannwhitney_p=float(pv)))
        print(f"  {name:24s} {a_.median():+9.3f} {b_.median():+10.3f} {pv:15.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "study9_representativeness.csv", index=False)
    worst = out["shift"].abs().max()   # weighted rows only; truncation rows carry None
    print(f"\nlargest shift between unweighted and weighted medians: {worst:.4f}")
    print(f"wrote {OUT / 'study9_representativeness.csv'}")


if __name__ == "__main__":
    main()
