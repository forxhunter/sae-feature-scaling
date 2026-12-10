#!/usr/bin/env python3
"""Sampling, truncation and shared-context checks for the study13 quantities.

* Reweighting: the 84 assays are a stratified sample (all low-coverage candidates, 40 of 156
  high-coverage ones). Each quantity is recomputed as a weighted median with weight 1 below
  0.75 coverage and 156/40 at or above, with a weighted protein bootstrap (study9 functions).
* Truncation: the nine constructs longer than the 1,024-token window against the others
  (two-sided Mann-Whitney U).
* Shared context: Spearman correlation of the dense-minus-Top-k gap with positional coverage
  and with the between-variant share of the dense representation (scaleup_results.csv), at
  assay level, with the correlation detectable at 80% power.

Output: outputs/study13_extra.txt
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_inference_revision import protein_of
from study9_representativeness import weighted_cluster_ci, weighted_median

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))


def main() -> None:
    w = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    meta = pd.read_csv(O / "scaleup_assays.csv").set_index("assay").loc[w.index]
    up = pd.read_csv(O / "scaleup_results.csv").set_index("assay").loc[w.index]
    k = lambda r, c: f"{r}|{c}|random|11"
    q = {
        "encode, z": w[k("zscored", "z")] - w[k("preact", "z")],
        "encode, nested": w[k("zscored", "nested")] - w[k("preact", "nested")],
        "Top-k step, z": w[k("preact", "z")] - w[k("topk", "z")],
        "Top-k step, nested": w[k("preact", "nested")] - w[k("topk", "nested")],
        "dense - Top-k, z": w[k("dense", "z")] - w[k("topk", "z")],
        "dense - Top-k, nested": w[k("dense", "nested")] - w[k("topk", "nested")],
        "random - pre-Top-k, nested": w[k("rand_proj", "nested")] - w[k("preact", "nested")],
    }
    wt = np.where(meta.coverage >= 0.75, 156 / 40, 1.0)
    g = [protein_of(a) for a in w.index]
    trunc = (meta.length > 1024).values
    out = [f"low-coverage assays {int((wt == 1).sum())}, high-coverage {int((wt > 1).sum())}, "
           f"truncated {int(trunc.sum())}"]
    shifts = []
    rows = []
    for name, v in q.items():
        um, wm = float(v.median()), weighted_median(v.values, wt)
        lo, hi = weighted_cluster_ci(v.values, wt, g)
        shifts.append(abs(wm - um))
        mw = stats.mannwhitneyu(v[trunc], v[~trunc])
        rows.append(dict(quantity=name, unweighted=um, weighted=wm, lo=lo, hi=hi, shift=wm - um,
                         trunc=float(v[trunc].median()), others=float(v[~trunc].median()),
                         p_trunc=mw.pvalue))
        out.append(f"{name:28s} unweighted {um:+.4f} weighted {wm:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                   f"shift {wm - um:+.4f} | truncated {v[trunc].median():+.4f} vs others "
                   f"{v[~trunc].median():+.4f} p={mw.pvalue:.3f}")
    out.append(f"largest shift {max(shifts):.4f}")
    for c in ("z", "nested"):
        gap = w[k("dense", c)] - w[k("topk", c)]
        for col in ("coverage", "between_share"):
            src = meta.coverage if col == "coverage" else up.between_share
            t = stats.spearmanr(src, gap)
            out.append(f"gap ({c}) vs {col}: rho {t.statistic:+.3f} p={t.pvalue:.3f}")
    z = (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(len(w) - 3)
    out.append(f"detectable |rho| at 80% power: {np.tanh(z):.3f}")
    pd.DataFrame(rows).to_csv(O / "study13_sampling.csv", index=False)
    text = "\n".join(out)
    (O / "study13_extra.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
