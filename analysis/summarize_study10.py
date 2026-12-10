#!/usr/bin/env python3
"""Summaries of the scaling matrix (study10) used by the revised manuscript.

Every gap is a median over assays of a paired per-assay difference, positive when the
dense input (or Top-k, for matched reductions) is ahead. Intervals are 95% percentile
bootstraps over 10,000 protein resamples (seed 0); sign tests are two-sided and count
proteins, after averaging the paired difference within each protein.

Outputs: outputs/study10_wide.csv (one row per assay, column rep|conv|scheme),
         outputs/study10_summary.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inference_revision import by_protein, clustered_median_ci, protein_of, sign_p

HERE = Path(__file__).resolve().parent


def load(o: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted((o / "study10").glob("*.csv"))]
    d = pd.concat(parts, ignore_index=True)
    d["key"] = d.rep + "|" + d.conv + "|" + d.scheme
    return d.pivot_table(index="assay", columns="key", values="r2")


def contrast(w, a, b, label, family):
    d = (w[a] - w[b]).dropna()
    g = [protein_of(x) for x in d.index]
    lo, hi = clustered_median_ci(d.values, g)
    pr = by_protein(d.index, d.values)
    wp, n_p, pp = sign_p(pr.values)
    return dict(family=family, contrast=label, a=a, b=b, n=len(d), median=float(d.median()),
                lo=lo, hi=hi, ahead=int((d > 0).sum()), wins_protein=wp, n_protein=n_p,
                p_protein=pp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    o = ap.parse_args().out_dir
    w = load(o)
    w.to_csv(o / "study10_wide.csv")
    print(f"{len(w)} assays\n")

    convs = ["z", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
             "sup1", "sup5", "nested"]
    reps = ["dense", "zscored", "rand_proj", "preact", "topk"]
    print("Median held-out R2, random folds")
    tab = pd.DataFrame({c: [w.get(f"{r}|{c}|random", pd.Series(dtype=float)).median()
                            for r in reps] for c in convs}, index=reps)
    print(tab.round(3).to_string(), "\n")
    print("Median held-out R2, position-held-out folds")
    pc = ["z", "floor0.25", "center", "nested"]
    tab = pd.DataFrame({c: [w.get(f"{r}|{c}|position", pd.Series(dtype=float)).median()
                            for r in reps] for c in pc}, index=reps)
    print(tab.round(3).to_string(), "\n")

    rows = []
    for sch in ("random", "position"):
        cs = convs if sch == "random" else pc
        for c in cs:
            for r in ("preact", "topk", "rand_proj"):
                # Gap to dense under the same convention, and to the z-scored dense input.
                rows.append(contrast(w, f"dense|{c}|{sch}", f"{r}|{c}|{sch}",
                                     f"dense - {r} ({c}, same convention, {sch})", "gap"))
                rows.append(contrast(w, f"dense|z|{sch}", f"{r}|{c}|{sch}",
                                     f"dense z - {r} ({c}, {sch})", "gap_vs_zdense"))
        for c in cs:
            rows.append(contrast(w, f"zscored|{c}|{sch}", f"preact|{c}|{sch}",
                                 f"encode stage ({c}, {sch})", "stage"))
            rows.append(contrast(w, f"preact|{c}|{sch}", f"topk|{c}|{sch}",
                                 f"Top-k stage ({c}, {sch})", "stage"))
            rows.append(contrast(w, f"rand_proj|{c}|{sch}", f"preact|{c}|{sch}",
                                 f"random projection - learned ({c}, {sch})", "random"))
    for arm in ("random_k", "global_thresh", "pca_64", "rand_proj_topk"):
        for c in ("z", "floor0.25", "center"):
            rows.append(contrast(w, f"topk|{c}|random", f"{arm}|{c}|random",
                                 f"Top-k - {arm} ({c})", "reductions"))
    s = pd.DataFrame(rows)
    s.to_csv(o / "study10_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s[["contrast", "n", "median", "lo", "hi", "ahead", "wins_protein", "p_protein"]]
          .round(4).to_string())

    picks = pd.concat([pd.read_csv(p) for p in (o / "study10").glob("*.csv")])
    picks = picks[(picks.conv == "nested") & (picks.picks.notna())]
    for (sch, rep), g in picks.groupby(["scheme", "rep"]):
        cnt = pd.Series(";".join(g.picks).split(";")).value_counts()
        print(sch, rep, dict(cnt))


if __name__ == "__main__":
    main()
