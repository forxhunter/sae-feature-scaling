#!/usr/bin/env python3
"""Select a stratified sample of ProteinGym assays spanning the shared-context range.

The question this addresses: the claim that a sparse recoding costs
between-variant variance, and that the cost is largest when candidates share most of
their context, rests on a single library. RBD is the only one of the four with a low
between-variant share, and a manipulation designed to test the relationship reproduced
its first half and refuted its second. Four libraries cannot support a claim about *when*
a method fails.

The mechanism claim does not need paired objectives. It is a statement about a
representation's behaviour on a library, measurable through prediction of a single
property, so the whole resource is available rather than the twenty-four proteins that
happen to carry two assays.

Shared context is set by how much of the construct the library actually mutates. A scan
covering every residue of a short protein leaves little in common between variants; a scan
of a 201-residue window inside a 1,273-residue construct leaves almost everything in
common. Coverage, the number of mutated residues over the construct length, is therefore
the design variable, and it is known from the metadata before any model is run.

Sampling is stratified on coverage rather than random, because 156 of 209 assays sit above
0.75 and a random sample would reproduce the very imbalance that made the original claim
rest on one point. Every assay below 0.75 is taken, and the dense band above it is
subsampled.

Output: outputs/scaleup_assays.csv, and one manifest per assay under
        outputs/scaleup_manifests/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
DMS = ROOT / "data/proteingym/DMS_ProteinGym_substitutions"
MUT = r"^([A-Za-z])(\d+)([A-Za-z])$"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-variants", type=int, default=1500,
                    help="cap per assay; keeps extraction affordable and equalizes "
                         "the influence of very large libraries")
    ap.add_argument("--max-len", type=int, default=1024,
                    help="assays longer than the model window are kept but flagged")
    ap.add_argument("--dense-band-sample", type=int, default=40,
                    help="how many of the 156 near-full-coverage assays to take")
    ap.add_argument("--min-variants", type=int, default=300)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    man_dir = args.out_dir / "scaleup_manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260807)

    meta = []
    for f in sorted(DMS.glob("*.csv")):
        try:
            d = pd.read_csv(f, usecols=["mutant", "mutated_sequence", "DMS_score"])
        except Exception:
            continue
        m = d["mutant"].str.extract(MUT)
        ok = m[1].notna()
        if ok.sum() < args.min_variants:
            continue
        d = d[ok].copy()
        d["pos"] = m.loc[ok, 1].astype(int)
        d["wt_aa"], d["mut_aa"] = m.loc[ok, 0], m.loc[ok, 2]
        L = len(d["mutated_sequence"].iloc[0])
        meta.append(dict(assay=f.stem, path=str(f), n=len(d),
                         n_pos=int(d["pos"].nunique()), length=L,
                         coverage=d["pos"].nunique() / L,
                         over_window=bool(L > args.max_len)))
    meta = pd.DataFrame(meta)

    # Stratify on coverage. Everything below 0.75 is scarce and all of it is taken.
    lo = meta[meta.coverage < 0.75]
    hi = meta[meta.coverage >= 0.75]
    take_hi = hi.sample(min(args.dense_band_sample, len(hi)), random_state=7)
    sel = pd.concat([lo, take_hi]).sort_values("coverage").reset_index(drop=True)

    kept = []
    for r in sel.itertuples():
        d = pd.read_csv(r.path, usecols=["mutant", "mutated_sequence", "DMS_score"])
        m = d["mutant"].str.extract(MUT)
        ok = m[1].notna()
        d = d[ok].copy()
        d["position"] = m.loc[ok, 1].astype(int) - 1     # 0-based, as the pipeline uses
        d["wt_aa"], d["mut_aa"] = m.loc[ok, 0].values, m.loc[ok, 2].values
        d = d.dropna(subset=["DMS_score"])
        if len(d) > args.max_variants:
            # Subsample by residue, not at random, so coverage is preserved rather than
            # thinned: a random cut would reduce the very quantity being stratified on.
            per = max(1, args.max_variants // max(d["position"].nunique(), 1))
            d = (d.groupby("position", group_keys=False)
                   .apply(lambda g: g.sample(min(len(g), per), random_state=3)))
            if len(d) > args.max_variants:
                d = d.sample(args.max_variants, random_state=3)
        if len(d) < args.min_variants:
            continue
        seq = d["mutated_sequence"].iloc[0]
        # Reconstruct the parent by reverting one variant's substitution.
        p0 = int(d["position"].iloc[0])
        parent = seq[:p0] + str(d["wt_aa"].iloc[0]) + seq[p0 + 1:]
        out = pd.DataFrame(dict(
            mutant=d["mutant"].values, position=d["position"].values,
            wt_aa=d["wt_aa"].values, mut_aa=d["mut_aa"].values,
            sequence=d["mutated_sequence"].values,
            obj_A=(d["DMS_score"].values - d["DMS_score"].mean()) / d["DMS_score"].std(),
            obj_B=np.nan, split="train"))
        wt = pd.DataFrame([dict(mutant="WT", position=-1, wt_aa="", mut_aa="",
                                sequence=parent, obj_A=np.nan, obj_B=np.nan,
                                split="wt")])
        pd.concat([wt, out]).to_csv(man_dir / f"{r.assay}.csv", index=False)
        kept.append(dict(assay=r.assay, n=len(out), n_pos=int(out.position.nunique()),
                         length=len(parent), coverage=out.position.nunique() / len(parent),
                         over_window=bool(len(parent) > args.max_len)))

    k = pd.DataFrame(kept).sort_values("coverage")
    k.to_csv(args.out_dir / "scaleup_assays.csv", index=False)

    print(f"assays selected: {len(k)}   total variants: {k.n.sum():,}")
    print(f"sequences exceeding the {args.max_len}-token window: "
          f"{int(k.over_window.sum())} (kept, flagged, truncated at extraction)\n")
    band = pd.cut(k.coverage, [0, .10, .25, .50, .75, 1.01],
                  labels=["<0.10", "0.10-0.25", "0.25-0.50", "0.50-0.75", ">0.75"])
    print("assays per coverage band (the design variable):")
    print(band.value_counts().sort_index().to_string())
    print(f"\nassays below 0.50 coverage, the informative regime: "
          f"{int((k.coverage < 0.50).sum())}   (previously: 1)")
    print(f"\nwrote scaleup_assays.csv and {len(k)} manifests to {man_dir}")


if __name__ == "__main__":
    main()
