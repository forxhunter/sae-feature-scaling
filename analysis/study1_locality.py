#!/usr/bin/env python3
"""Study 1. Is the tradeoff local, and does the statistic survive its own control?

Three predictions were recorded in the plan before this was run:

1. On different-property pairs the contested fraction is small, under a third.
2. On same-property pairs it is near the level expected from noise alone. These pairs
   cannot contain a real tradeoff, so whatever they show is the statistic's floor.
3. The contested fraction rises as the two assays' overall correlation falls.

The second is the gate. If the two pair types cannot be told apart, the statistic is not
measuring conflict and nothing downstream is worth running.

The operational consequence is measured alongside, because a fraction of residues is not
by itself a reason to change any method. At each residue, take the substitution that is
best for one property and record its percentile for the other. If the tradeoff is local,
that percentile should be high at agreeing residues, meaning no choice was required, and
low at contested ones.

The noise floor has to preserve the global correlation between the two assays, which an
earlier version of this script did not. Permuting the pairing within a residue destroys
*all* association, including the global agreement between the properties, and returns a
contested fraction near one half for every pair. That answers the wrong question: whether
the two assays are related at all, which is not in doubt.

The correct null holds the global relationship fixed and destroys only its *positional*
structure. Residue labels are permuted across variants, so each synthetic residue draws
its substitutions from the library at large. Both marginals, the global correlation and
the distribution of substitutions per residue are preserved; what is removed is any
tendency for particular residues to carry particular tradeoffs. The contested fraction
under that null is what a protein with no positional tradeoff structure would show.

Output: outputs/study1_locality.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
DMS = ROOT / "data/proteingym/DMS_ProteinGym_substitutions"
MIN_PER = 8
N_PERM = 200


def load_assay(name):
    d = pd.read_csv(DMS / f"{name}.csv")
    m = d["mutant"].str.extract(r"^([A-Za-z])(\d+)([A-Za-z])$")
    ok = m[1].notna()
    d = d[ok].copy()
    d["pos"] = m.loc[ok, 1].astype(int)
    return d[["mutant", "pos", "DMS_score"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-per-position", type=int, default=MIN_PER)
    ap.add_argument("--min-shared", type=int, default=100,
                    help="minimum variants measured in BOTH assays of a pair")
    ap.add_argument("--min-positions", type=int, default=20,
                    help="minimum residues clearing --min-per-position")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    pairs = pd.read_csv(args.out_dir / "assay_pairs.csv")
    rng = np.random.default_rng(20260806)
    rows = []

    for _, p in pairs.iterrows():
        try:
            a, b = load_assay(p.assay_a), load_assay(p.assay_b)
        except FileNotFoundError:
            continue
        m = a.merge(b, on=["mutant", "pos"], suffixes=("_a", "_b"))
        if len(m) < args.min_shared:
            continue
        overall = float(np.corrcoef(m.DMS_score_a, m.DMS_score_b)[0, 1])

        site_r, greedy_agree, greedy_cont, counts = {}, [], [], []
        for pos, g in m.groupby("pos"):
            if len(g) < args.min_per_position:
                continue
            x, y = g.DMS_score_a.to_numpy(), g.DMS_score_b.to_numpy()
            if x.std() == 0 or y.std() == 0:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            site_r[pos] = r
            counts.append(len(g))
            pct = float((y < y[np.argmax(x)]).mean())
            (greedy_cont if r < 0 else greedy_agree).append(pct)
        if len(site_r) < args.min_positions:
            continue
        vals = np.array(list(site_r.values()))
        contested = float((vals < 0).mean())

        # Noise floor with the global correlation preserved: permute which residue
        # each variant belongs to, keeping the substitution counts per residue. Real
        # positional structure is destroyed; the assays' overall agreement is not.
        eligible = m.groupby("pos").filter(
            lambda g: len(g) >= args.min_per_position
            and g.DMS_score_a.std() > 0 and g.DMS_score_b.std() > 0)
        sizes = eligible.groupby("pos").size().to_numpy()
        xa = eligible.DMS_score_a.to_numpy()
        yb = eligible.DMS_score_b.to_numpy()
        null = []
        for _ in range(N_PERM):
            order = rng.permutation(len(xa))
            xs, ys = xa[order], yb[order]
            c = tot = 0
            start = 0
            for s in sizes:
                u, v = xs[start:start + s], ys[start:start + s]
                start += s
                if u.std() > 0 and v.std() > 0:
                    tot += 1
                    if np.corrcoef(u, v)[0, 1] < 0:
                        c += 1
            if tot:
                null.append(c / tot)
        null = np.array(null)

        rows.append(dict(
            protein=p.protein, pair_type=p.pair_type, confidence=p.confidence,
            assay_a=p.assay_a, assay_b=p.assay_b, n_shared=len(m),
            n_positions=len(site_r), median_subs=float(np.median(counts)),
            overall_corr=overall, contested_fraction=contested,
            null_contested=float(null.mean()),
            excess_over_null=contested - float(null.mean()),
            p_vs_null=float((null >= contested).mean()),
            greedy_pct_agreeing=float(np.mean(greedy_agree)) if greedy_agree else np.nan,
            greedy_pct_contested=float(np.mean(greedy_cont)) if greedy_cont else np.nan))
        print(f"  {p.protein:18s} {p.pair_type:19s} contested={contested:.2f} "
              f"null={null.mean():.2f} r={overall:+.2f}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(args.out_dir / "study1_locality.csv", index=False)
    hi = d[d.confidence == "high"]

    print("\n" + "=" * 74)
    print("GATE: do different-property and same-property pairs separate?\n")
    print(hi.groupby("pair_type")[["contested_fraction", "null_contested",
                                   "excess_over_null", "overall_corr"]]
          .agg(["mean", "std"]).round(3).to_string())
    g1 = hi[hi.pair_type == "different_property"].excess_over_null.dropna()
    g2 = hi[hi.pair_type == "same_property"].excess_over_null.dropna()
    if len(g1) > 1 and len(g2) > 1:
        u = stats.mannwhitneyu(g1, g2, alternative="greater")
        print(f"\n  excess contested fraction over each pair's own noise floor:")
        print(f"    different-property  {g1.mean():+.3f}  (n={len(g1)})")
        print(f"    same-property       {g2.mean():+.3f}  (n={len(g2)})")
        print(f"    Mann-Whitney one-sided p = {u.pvalue:.4f}")

    print("\nOperational consequence, high-confidence different-property pairs:\n")
    dd = hi[hi.pair_type == "different_property"]
    print(f"  best-for-A substitution, its percentile for B")
    print(f"    at agreeing residues  {dd.greedy_pct_agreeing.mean():.0%}")
    print(f"    at contested residues {dd.greedy_pct_contested.mean():.0%}")

    print("\nPrediction 3: contested fraction against overall assay correlation\n")
    for t, g in hi.groupby("pair_type"):
        if len(g) > 2:
            s = stats.spearmanr(g.overall_corr, g.contested_fraction)
            print(f"  {t:19s} rho={s.statistic:+.3f}  p={s.pvalue:.3f}  n={len(g)}")
    print("\nwrote study1_locality.csv")


if __name__ == "__main__":
    main()
