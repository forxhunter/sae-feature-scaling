#!/usr/bin/env python3
"""Protein-level tests, study-wide Holm, and equivalence intervals for the 84-assay study.

Two changes to the inference, both prompted by review.

*Protein as the unit of the sign test.* Bootstrap intervals already resample whole proteins,
because eight of the 73 proteins contribute two or three assays. The exact sign tests did
not: they counted assays. Here every paired difference is first averaged within a protein,
and the sign test counts proteins. Assay-level tests are kept alongside for comparison.

*One confirmatory family for this paper.* The earlier study-wide table also corrected four
selection endpoints from a separate multi-objective study that is no longer part of this
manuscript. They are dropped, leaving the fourteen tests of the 84-assay analysis. Holm is
applied to the protein-level p-values (step-down, adjusted values made monotone with a
running maximum).

All sign tests are two-sided, as in the earlier assay-level analysis.

Equivalence: two one-sided tests at level 0.05 correspond to a 90% interval inside the
margin. Intervals are percentile bootstraps of the median paired difference over 10,000
protein resamples (seed 0). The smallest margin that each interval would satisfy is
reported, so readers can apply their own margin.

Outputs: outputs/multiplicity.csv, outputs/equivalence_tost.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def protein_of(assay: str) -> str:
    return "_".join(assay.split("_")[:2])


def sign_p(d, alternative="two-sided"):
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0)]
    return int((d > 0).sum()), len(d), stats.binomtest(int((d > 0).sum()), len(d), 0.5,
                                                       alternative=alternative).pvalue


def by_protein(assays, d):
    s = pd.Series(np.asarray(d, float), index=[protein_of(a) for a in assays])
    return s.groupby(level=0).mean()


def clustered_median_ci(v, groups, level=0.95, reps=10000, seed=0):
    rng = np.random.default_rng(seed)
    v, g = np.asarray(v, float), np.asarray(groups)
    uniq = np.unique(g)
    by = {u: v[g == u] for u in uniq}
    out = [np.median(np.concatenate([by[u] for u in rng.choice(uniq, len(uniq), True)]))
           for _ in range(reps)]
    a = (1 - level) / 2 * 100
    return tuple(np.percentile(out, [a, 100 - a]))


def collect(o: Path):
    sf = pd.read_csv(o / "study7_stages_fair.csv")
    cf = pd.read_csv(o / "study6_conditioning_full.csv")
    sp = pd.read_csv(o / "study3_topk_specific.csv")
    ks = pd.read_csv(o / "study5_nested_k.csv")
    # study7's random projection was seeded with Python's salted hash() and cannot be
    # reproduced; the fixed-seed draw of study10, scaled the same way as the encoder, is used.
    w10 = pd.read_csv(o / "study10_wide.csv", index_col=0)
    tests = [
        ("stage decomposition", "Encode stage costs accuracy under the floor", sf.assay,
         sf.zscored - sf.preact_floor, "two-sided"),
        ("stage decomposition", "Top-k step changes accuracy under the floor", sf.assay,
         sf.preact_floor - sf.topk_floor, "two-sided"),
        ("stage decomposition", "Dense leads the floored Top-k codes", sf.assay,
         sf.dense - sf.topk_floor, "two-sided"),
        ("stage decomposition", "Dense leads the floored pre-Top-k code", sf.assay,
         sf.dense - sf.preact_floor, "two-sided"),
        ("stage decomposition", "Random projection leads the learned encoder under the floor",
         w10.index, w10["rand_proj|floor0.25|random"] - w10["preact|floor0.25|random"],
         "two-sided"),
        ("scaling remedies", "5% support filter beats Top-k", cf.assay,
         cf["act0.05"] - cf.topk, "two-sided"),
        ("scaling remedies", "Centring without scaling beats Top-k", cf.assay,
         cf.center_only - cf.topk, "two-sided"),
        ("scaling remedies", "Variance floor beats Top-k", cf.assay,
         cf.sd_floor - cf.topk, "two-sided"),
        ("matched reductions", "Top-k beats an extended penalty grid", sp.assay,
         sp.topk - sp.preact_wide, "two-sided"),
        ("matched reductions", "Top-k beats random coordinates", sp.assay,
         sp.topk - sp.random_k, "two-sided"),
        ("matched reductions", "Top-k beats rank-matched PCA", sp.assay,
         sp.topk - sp.pca_64, "two-sided"),
        ("matched reductions", "Top-k differs from a global threshold", sp.assay,
         sp.topk - sp.global_thresh, "two-sided"),
        ("sparsity sweep", "Dense leads nested selection of k", ks.assay,
         ks.dense - ks.nested, "two-sided"),
    ]
    rows = []
    for fam, claim, assays, d, alt in tests:
        w, n, p = sign_p(d, alt)
        pr = by_protein(assays, d)
        wp, nprot, pp = sign_p(pr.values, alt)
        rows.append(dict(family=fam, claim=claim, alternative=alt, wins_assay=w, n_assay=n,
                         p_assay=p, wins_protein=wp, n_protein=nprot, p_protein=pp))
    up = pd.read_csv(o / "scaleup_results.csv")
    t = stats.spearmanr(up.between_share, up.gap)
    g = up.assign(protein=up.assay.map(protein_of)).groupby("protein")[["between_share", "gap"]].mean()
    tp = stats.spearmanr(g.between_share, g.gap)
    rows.append(dict(family="robustness", claim="Dense gap varies with shared context",
                     alternative="two-sided", wins_assay=np.nan, n_assay=len(up), p_assay=t.pvalue,
                     wins_protein=np.nan, n_protein=len(g), p_protein=tp.pvalue))
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    o = ap.parse_args().out_dir

    d = collect(o)
    d["holm_protein"] = holm(d.p_protein)
    d["holm_assay"] = holm(d.p_assay)
    d["survives"] = d.holm_protein < 0.05
    d = d.sort_values("p_protein").reset_index(drop=True)
    d.to_csv(o / "multiplicity.csv", index=False)
    pd.set_option("display.width", 220)
    print(d[["claim", "wins_assay", "n_assay", "p_assay", "wins_protein", "n_protein",
             "p_protein", "holm_protein", "survives"]].to_string())

    sf = pd.read_csv(o / "study7_stages_fair.csv")
    sp = pd.read_csv(o / "study3_topk_specific.csv")
    w10 = pd.read_csv(o / "study10_wide.csv", index_col=0)
    eq = []
    for label, assays, d_ in (
            ("dense - floored pre-Top-k code", sf.assay, sf.dense - sf.preact_floor),
            ("dense - floored Top-k code", sf.assay, sf.dense - sf.topk_floor),
            ("Top-k step under the floor", sf.assay, sf.preact_floor - sf.topk_floor),
            ("Top-k - global threshold (z-scored)", sp.assay, sp.topk - sp.global_thresh),
            ("dense - pre-Top-k code, convention selected on validation", w10.index,
             w10["dense|nested|random"] - w10["preact|nested|random"]),
            ("dense - Top-k code, convention selected on validation", w10.index,
             w10["dense|nested|random"] - w10["topk|nested|random"])):
        g = [protein_of(a) for a in assays]
        lo90, hi90 = clustered_median_ci(d_.values, g, 0.90)
        lo95, hi95 = clustered_median_ci(d_.values, g, 0.95)
        eq.append(dict(contrast=label, median=float(np.median(d_)), lo90=lo90, hi90=hi90,
                       lo95=lo95, hi95=hi95, smallest_margin=max(abs(lo90), abs(hi90)),
                       equivalent_at_0198=bool(max(abs(lo90), abs(hi90)) < 0.0198)))
    e = pd.DataFrame(eq)
    e.to_csv(o / "equivalence_tost.csv", index=False)
    print()
    print(e.to_string())


if __name__ == "__main__":
    main()
