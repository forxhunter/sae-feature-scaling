#!/usr/bin/env python3
"""Study 1b. The locality gate, re-tested with the confound modelled instead of matched.

The first version compared two groups of pairs, eleven against four, and the corrected
null then showed no separation. Two things were wrong with that design rather than with
the question.

*It threw away most of the data.* Only high-confidence pairs entered, so many of the forty
pairs were unused. The low-confidence pairs are not uninformative; their classification is
arguable, which is a covariate rather than a reason for exclusion.

*It handled the confound by matching rather than by modelling.* Same-property pairs agree
more globally than different-property pairs, 0.71 against 0.41, and the contested fraction
depends strongly on that global agreement. A two-group test asks whether the groups differ
while they also differ in the variable that drives the outcome.

So this fits, over all pairs with usable data:

    excess_over_null ~ pair_type + overall_correlation + log(n_positions)

where the excess already has each pair's own null subtracted, and that null preserves the
global correlation. The coefficient on pair_type is the quantity of interest: whether a
genuine property conflict produces more positional structure than two measurements of the
same property, once global agreement is held fixed.

A second question is asked of the same data, and it decides whether the locality idea
survives in any form: is the excess different from zero at all? If both pair types show
real positional structure, the phenomenon exists but is not specific to property
conflicts, and the honest description changes from "tradeoffs are local" to "assay
disagreement is local".

Output: outputs/study1b_powered.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def ols(X, y):
    """Least squares with heteroscedasticity-consistent (HC3) standard errors."""
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    adj = resid / np.clip(1 - h, 1e-8, None)
    S = (X * adj[:, None]).T @ (X * adj[:, None])
    cov = XtXi @ S @ XtXi
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    t = beta / np.where(se > 0, se, np.nan)
    p = 2 * stats.t.sf(np.abs(t), max(len(y) - X.shape[1], 1))
    return beta, se, t, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    d = pd.read_csv(args.out_dir / "study1_locality.csv").dropna(
        subset=["excess_over_null", "overall_corr", "n_positions"]).copy()
    d["is_different"] = (d.pair_type == "different_property").astype(float)
    d["is_lowconf"] = (d.confidence == "low").astype(float)
    d["log_n"] = np.log(d.n_positions)

    print(f"pairs with usable data: {len(d)}  "
          f"(different {int(d.is_different.sum())}, "
          f"same {int((1 - d.is_different).sum())}; "
          f"low-confidence {int(d.is_lowconf.sum())})\n")

    y = d.excess_over_null.to_numpy()
    print("Q1. Is there positional structure at all?  excess over each pair's own null\n")
    t1 = stats.ttest_1samp(y, 0)
    print(f"  all pairs          mean {y.mean():+.4f}  t={t1.statistic:+.2f}  "
          f"p={t1.pvalue:.4f}  n={len(y)}")
    for lab, sel in (("different-property", d.is_different == 1),
                     ("same-property", d.is_different == 0)):
        x = y[sel.to_numpy()]
        if len(x) > 1:
            tt = stats.ttest_1samp(x, 0)
            print(f"  {lab:18s} mean {x.mean():+.4f}  t={tt.statistic:+.2f}  "
                  f"p={tt.pvalue:.4f}  n={len(x)}")

    print("\nQ2. Does a genuine property conflict add positional structure,")
    print("    once global agreement and residue count are held fixed?\n")
    names = ["intercept", "different_property", "overall_corr", "log_n_positions"]
    X = np.column_stack([np.ones(len(d)), d.is_different, d.overall_corr, d.log_n])
    beta, se, t, p = ols(X, y)
    print(f"  {'term':22s}{'coef':>10s}{'se':>9s}{'t':>7s}{'p':>9s}")
    for n_, b_, s_, t_, p_ in zip(names, beta, se, t, p):
        print(f"  {n_:22s}{b_:>+10.4f}{s_:>9.4f}{t_:>+7.2f}{p_:>9.4f}")

    Xc = np.column_stack([X, d.is_lowconf])
    b2, _, _, p2 = ols(Xc, y)
    print(f"\n  adding a confidence covariate: different_property coef "
          f"{b2[1]:+.4f} (p={p2[1]:.4f})")

    resid_sd = float(np.std(y - X @ beta, ddof=X.shape[1]))
    n1, n0 = int(d.is_different.sum()), int((1 - d.is_different).sum())
    mde = (stats.t.ppf(0.975, len(y) - 4) + stats.t.ppf(0.8, len(y) - 4)) * \
        resid_sd * np.sqrt(1 / max(n1, 1) + 1 / max(n0, 1))
    print(f"\n  smallest pair-type difference detectable at 80% power: {mde:.4f}")
    print(f"  observed: {beta[1]:+.4f}")
    verdict = ("inside the detectable bound, so this is uninformative rather than null"
               if abs(beta[1]) < mde else "outside the bound, so the null is meaningful")
    print(f"  -> {verdict}")

    d.to_csv(args.out_dir / "study1b_powered.csv", index=False)

    # The manuscript quotes these summaries, not the per-pair rows, so they are released
    # as their own file. They were previously printed only to stdout, which left them
    # unregistered: three of them drifted and the prose stated the opposite direction
    # from the released analysis before this was caught.
    summary = pd.DataFrame([
        dict(quantity="excess, all pairs", value=float(y.mean()),
             p=float(t1.pvalue), n=len(y)),
        dict(quantity="excess, different-property",
             value=float(y[(d.is_different == 1).to_numpy()].mean()),
             p=float("nan"), n=int(d.is_different.sum())),
        dict(quantity="excess, same-property",
             value=float(y[(d.is_different == 0).to_numpy()].mean()),
             p=float("nan"), n=int((1 - d.is_different).sum())),
        dict(quantity="property-conflict coefficient", value=float(beta[1]),
             p=float(p[1]), n=len(y)),
        dict(quantity="property-conflict coefficient, confidence-adjusted",
             value=float(b2[1]), p=float(p2[1]), n=len(y)),
        dict(quantity="minimum detectable pair-type difference", value=float(mde),
             p=float("nan"), n=len(y)),
    ])
    summary.to_csv(args.out_dir / "study1b_summary.csv", index=False)
    print("\nwrote study1b_powered.csv and study1b_summary.csv")


if __name__ == "__main__":
    main()
