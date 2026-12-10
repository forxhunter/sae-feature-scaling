#!/usr/bin/env python3
"""Classify every ProteinGym assay pair before any tradeoff statistic is computed.

The locality claim needs a control that is internal to the data, and ProteinGym supplies
one. Some proteins carry two assays of the *same* property, measured by different
laboratories or in different conditions. Those pairs cannot contain a real tradeoff, so
whatever the tradeoff statistic reports there is its noise floor. Pairs measuring
different properties are where a tradeoff is possible.

The classification has to be fixed before any result is examined, or it becomes a way of
sorting pairs into whichever bin makes the answer come out. It is therefore written here,
by hand, from assay names and the published assay descriptions, with an explicit
confidence level:

    high    the two assays plainly measure different properties, or plainly the same one
    low     the distinction is arguable and the pair is reported separately, never pooled

Only high-confidence pairs enter the primary comparison. Low-confidence pairs are
reported as a sensitivity analysis, so a reader can see whether the conclusion depends on
the judgement calls.

The recurring different-property pattern in this resource is an "is the protein there"
assay (abundance, expression, surface display) against a "does it work" assay (activity,
function, binding). That is the stability-versus-function axis, and it is the pairing for
which a positional tradeoff is expected.

Output: outputs/assay_pairs.csv
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
DMS = ROOT / "data/proteingym/DMS_ProteinGym_substitutions"

# Property assigned to each assay, and the confidence that the assignment is meaningful.
# "presence" = is the protein made and folded; "function" = does it act.
ASSAY_PROPERTY = {
    # --- unambiguous presence-versus-function pairs -------------------------------
    "CP2C9_HUMAN_Amorosi_2021_abundance": ("presence", "high"),
    "CP2C9_HUMAN_Amorosi_2021_activity": ("function", "high"),
    "HXK4_HUMAN_Gersing_2023_abundance": ("presence", "high"),
    "HXK4_HUMAN_Gersing_2022_activity": ("function", "high"),
    "KCNE1_HUMAN_Muhammad_2023_expression": ("presence", "high"),
    "KCNE1_HUMAN_Muhammad_2023_function": ("function", "high"),
    "KCNJ2_MOUSE_Coyote-Maestas_2022_surface": ("presence", "high"),
    "KCNJ2_MOUSE_Coyote-Maestas_2022_function": ("function", "high"),
    "OXDA_RHOTO_Vanella_2023_expression": ("presence", "high"),
    "OXDA_RHOTO_Vanella_2023_activity": ("function", "high"),
    "PTEN_HUMAN_Matreyek_2021": ("presence", "high"),
    "PTEN_HUMAN_Mighell_2018": ("function", "high"),
    "Q53Z42_HUMAN_McShan_2019_expression": ("presence", "high"),
    "Q53Z42_HUMAN_McShan_2019_binding-TAPBPR": ("function", "high"),
    "RASK_HUMAN_Weng_2022_abundance": ("presence", "high"),
    "RASK_HUMAN_Weng_2022_binding-DARPin_K55": ("function", "high"),
    "S22A1_HUMAN_Yee_2023_abundance": ("presence", "high"),
    "S22A1_HUMAN_Yee_2023_activity": ("function", "high"),
    "SPIKE_SARS2_Starr_2020_expression": ("presence", "high"),
    "SPIKE_SARS2_Starr_2020_binding": ("function", "high"),
    "VKOR1_HUMAN_Chiasson_2020_abundance": ("presence", "high"),
    "VKOR1_HUMAN_Chiasson_2020_activity": ("function", "high"),
    # --- same property, different laboratory or cell line -------------------------
    "A0A2Z5U3Z0_9INFA_Doud_2016": ("fitness", "high"),
    "A0A2Z5U3Z0_9INFA_Wu_2014": ("fitness", "high"),
    "BLAT_ECOLX_Deng_2012": ("resistance", "high"),
    "BLAT_ECOLX_Firnberg_2014": ("resistance", "high"),
    "BLAT_ECOLX_Jacquier_2013": ("resistance", "high"),
    "BLAT_ECOLX_Stiffler_2015": ("resistance", "high"),
    "DYR_ECOLI_Nguyen_2023": ("fitness", "high"),
    "DYR_ECOLI_Thompson_2019": ("fitness", "high"),
    "NPC1_HUMAN_Erwood_2022_HEK293T": ("function", "high"),
    "NPC1_HUMAN_Erwood_2022_RPE1": ("function", "high"),
    "RPC1_LAMBD_Li_2019_high-expression": ("fitness", "high"),
    "RPC1_LAMBD_Li_2019_low-expression": ("fitness", "high"),
    # --- same property under different selection conditions -----------------------
    "HSP82_YEAST_Cote-Hammarlof_2020_growth-H2O2": ("fitness", "low"),
    "HSP82_YEAST_Flynn_2019": ("fitness", "low"),
    "HSP82_YEAST_Mishra_2016": ("fitness", "low"),
    "P53_HUMAN_Giacomelli_2018_Null_Etoposide": ("fitness", "low"),
    "P53_HUMAN_Giacomelli_2018_Null_Nutlin": ("fitness", "low"),
    "P53_HUMAN_Giacomelli_2018_WT_Nutlin": ("fitness", "low"),
    "P53_HUMAN_Kotler_2018": ("fitness", "low"),
    "RL40A_YEAST_Mavor_2016": ("fitness", "low"),
    "RL40A_YEAST_Roscoe_2013": ("fitness", "low"),
    "RL40A_YEAST_Roscoe_2014": ("fitness", "low"),
    # --- genuinely arguable -------------------------------------------------------
    "CAR11_HUMAN_Meitlis_2020_gof": ("function_gain", "low"),
    "CAR11_HUMAN_Meitlis_2020_lof": ("function_loss", "low"),
    "CCDB_ECOLI_Adkar_2012": ("fitness", "low"),
    "CCDB_ECOLI_Tripathi_2016": ("fitness", "low"),
    "F7YBW8_MESOW_Aakre_2015": ("function", "low"),
    "F7YBW8_MESOW_Ding_2023": ("fitness", "low"),
    "SPG1_STRSG_Olson_2014": ("function", "low"),
    "SPG1_STRSG_Wu_2016": ("fitness", "low"),
    "SRC_HUMAN_Ahler_2019": ("function", "low"),
    "SRC_HUMAN_Nguyen_2022": ("function", "low"),
    "SRC_HUMAN_Chakraborty_2023_binding-DAS_25uM": ("function_drug", "low"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    by = {}
    for f in sorted(DMS.glob("*.csv")):
        b = f.stem
        m = re.match(r"^([A-Z0-9]+_[A-Z0-9]+)_", b)
        if m:
            by.setdefault(m.group(1), []).append(b)

    rows = []
    unknown = []
    for protein, assays in sorted(by.items()):
        if len(assays) < 2:
            continue
        for a, b in itertools.combinations(sorted(assays), 2):
            pa, ca = ASSAY_PROPERTY.get(a, (None, None))
            pb, cb = ASSAY_PROPERTY.get(b, (None, None))
            if pa is None or pb is None:
                unknown.extend([x for x in (a, b) if x not in ASSAY_PROPERTY])
                continue
            same = pa == pb
            conf = "high" if ca == "high" and cb == "high" else "low"
            rows.append(dict(protein=protein, assay_a=a, assay_b=b,
                             property_a=pa, property_b=pb,
                             pair_type="same_property" if same else "different_property",
                             confidence=conf))

    d = pd.DataFrame(rows).sort_values(["pair_type", "confidence", "protein"])
    d.to_csv(args.out_dir / "assay_pairs.csv", index=False)

    print("Assay pairs, classified before any statistic was computed\n")
    print(d.groupby(["pair_type", "confidence"]).size().to_string())
    print(f"\ntotal pairs: {len(d)}   proteins: {d.protein.nunique()}")
    if unknown:
        print(f"\nunclassified assays ({len(set(unknown))}): {sorted(set(unknown))}")
    print("\nHigh-confidence pairs, which carry the primary comparison:\n")
    hi = d[d.confidence == "high"]
    for t, g in hi.groupby("pair_type"):
        print(f"  {t} ({len(g)}):")
        for _, r in g.iterrows():
            print(f"    {r.protein:18s} {r.property_a:9s} vs {r.property_b}")
    print("\nwrote assay_pairs.csv")


if __name__ == "__main__":
    main()
