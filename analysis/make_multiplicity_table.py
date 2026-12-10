#!/usr/bin/env python3
"""Study-wide multiplicity accounting.

Each family in this study is corrected within itself -- Holm across libraries for the
selection endpoints, and so on -- but nothing states how many hypotheses the study examined
in total. With this many analyses, a result at p = 0.04 is weak evidence whatever its
family says, and a reader cannot tell which of our conclusions survive that observation
without doing the bookkeeping themselves.

This script does it. Every confirmatory test is listed with its family, its raw p, and a
Holm correction applied across the whole study rather than within a family. Exploratory
analyses are listed and marked, but excluded from the correction, because correcting over
tests that were never intended as confirmatory would be its own distortion.

The point is not that everything survives. Several central results sit below 1e-9 and are
untouched by any correction; the honest casualties are the marginal ones, and naming them
is what makes the rest credible.

Output: outputs/multiplicity.csv, and the LaTeX table body on stdout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def sign_p(wins, n):
    return stats.binomtest(int(wins), int(n), 0.5).pvalue


def collect(o: Path):
    rows = []

    def add(family, claim, p, confirmatory=True):
        rows.append(dict(family=family, claim=claim, p=float(p),
                         confirmatory=bool(confirmatory)))

    sf = pd.read_csv(o / "study7_stages_fair.csv")
    n = len(sf)
    for name, d in (("encode stage costs under fair scaling",
                     sf.zscored - sf.preact_floor),
                    ("top-k stage is not free under fair scaling",
                     sf.preact_floor - sf.topk_floor),
                    ("dense leads the released top-k codes",
                     sf.dense - sf.topk_floor),
                    ("dense leads floored pre-activations",
                     sf.dense - sf.preact_floor)):
        add("stage decomposition", name, sign_p((d > 0).sum(), n))
    add("stage decomposition", "random projection leads the learned encoder",
        sign_p((sf.rand_proj - sf.preact_floor > 0).sum(), n))

    cf = pd.read_csv(o / "study6_conditioning_full.csv")
    for arm, label in (("act0.05", "5% support threshold beats top-k"),
                       ("center_only", "centring without scaling beats top-k"),
                       ("sd_floor", "variance floor beats top-k")):
        add("conditioning fixes", label,
            sign_p((cf[arm] - cf.topk > 0).sum(), len(cf)))

    sp = pd.read_csv(o / "study3_topk_specific.csv")
    for col, label in (("preact_wide", "top-k beats an extended penalty grid"),
                       ("random_k", "top-k beats random coordinates"),
                       ("pca_64", "top-k beats rank-matched PCA"),
                       ("global_thresh", "top-k differs from a global threshold")):
        add("matched reductions", label,
            sign_p((sp.topk - sp[col] > 0).sum(), len(sp)))

    ks = pd.read_csv(o / "study5_nested_k.csv")
    add("sparsity sweep", "dense leads nested-k selection",
        sign_p((ks.dense - ks.nested > 0).sum(), len(ks)))

    up = pd.read_csv(o / "scaleup_results.csv")
    add("refuted mechanism", "dense advantage grows with shared context",
        stats.spearmanr(up.between_share, up.gap).pvalue)

    prim = pd.read_csv(o / "statistics_primary.csv")
    for r in prim.itertuples():
        add("selection endpoints",
            f"feature groups improve selection on {r.dataset.upper()}",
            r.p_value if hasattr(r, "p_value") else 1.0)

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    d = collect(args.out_dir)
    conf = d[d.confirmatory].sort_values("p").reset_index(drop=True)
    m = len(conf)
    # Holm across the whole study.
    conf["holm"] = np.minimum.accumulate(
        np.minimum(1.0, (m - np.arange(m)) * conf.p.values)[::-1])[::-1]
    conf["survives"] = conf.holm < 0.05
    conf.to_csv(args.out_dir / "multiplicity.csv", index=False)

    print(f"{m} confirmatory tests across {conf.family.nunique()} families")
    print(f"{int(conf.survives.sum())} survive Holm correction over the whole study\n")
    for r in conf.itertuples():
        mark = "survives" if r.survives else "DOES NOT SURVIVE"
        print(f"  {r.p:9.2e} -> {r.holm:9.2e}  {mark:16s} {r.claim}")

    print("\n--- LaTeX rows ---")
    for r in conf.itertuples():
        p = "$<10^{-9}$" if r.p < 1e-9 else f"${r.p:.3g}$".replace("e-0", r"\times10^{-")
        p = p if "times" not in p else p.replace("$", "") .join(["$", "}$"])
        h = "$<10^{-9}$" if r.holm < 1e-9 else f"{r.holm:.3g}"
        print(f"{r.claim} & {r.family} & {p} & {h} & "
              f"{'yes' if r.survives else 'no'} \\\\")


if __name__ == "__main__":
    main()
