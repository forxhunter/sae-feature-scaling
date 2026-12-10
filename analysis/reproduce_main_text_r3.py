#!/usr/bin/env python3
"""Regenerate every number and table of the paper from data/results/.

Run from the supplement root:

    python code/reproduce_main_text.py

Prints the diagnostics of Section 4.1, the data summary of Section 3, the full study13 summary
(Sections 4.1-4.9 and the appendix), the sampling and truncation checks, and the equivalence
margin; writes every LaTeX table of the paper to reproduced_tables/ so they can be compared
with the manuscript. Requires numpy, pandas, scipy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RESULTS_DIR", str(ROOT / "data" / "results"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(os.environ["RESULTS_DIR"])


def section3_and_diagnostics() -> None:
    sf = pd.read_csv(R / "study7_stages_fair.csv")
    sa = pd.read_csv(R / "scaleup_assays.csv")
    use = sa[sa.assay.isin(set(sf.assay))]
    print("== Section 3: data")
    print(f"assays {len(sf)}, proteins {sf.protein.nunique()}; construct length "
          f"{use.length.min():,} to {use.length.max():,}; variants {sf.n.min():,} to {sf.n.max():,}; "
          f"coverage {use.coverage.min():.2f} to {use.coverage.max():.2f}")
    print("\n== Section 4.1: live-latent diagnostics (all variants of each assay)")
    print(f"pre-Top-k live latents (median) {sf.P_live.median():,.0f}; active on <1% of variants "
          f"{sf.P_rare.median():,.0f}")
    print(f"smallest live SD (median assay) {sf.P_min_sd.median():.2e}; median live SD "
          f"{sf.P_med_sd.median():.3f}; penalty-weight ratio "
          f"{np.median((sf.P_min_sd / sf.P_med_sd) ** 2):.1e} (median of per-assay ratios); "
          f"ratio of medians {(sf.P_min_sd.median() / sf.P_med_sd.median()) ** 2:.1e}")
    rp = pd.read_csv(R / "randproj_diagnostics.csv")
    print(f"random projection rare latents (median) {rp.R_rare.median():.0f}")


def margin() -> None:
    q = pd.read_csv(R / "prediction_quality.csv")
    piv = q.pivot_table(index=["dataset", "objective"], columns="representation", values="test_r2")
    d = (piv["dense_l60"] - piv["dense"]).abs()
    print("\n== Appendix B: equivalence margin")
    print(f"median |block 60 - final block| over {len(d)} pairs: {d.median():.4f}; "
          f"without RBD: {d.drop('rbd', level=0).median():.4f}")


def main() -> None:
    section3_and_diagnostics()
    import summarize_study13
    import summarize_study13_extra
    import make_tables_r3
    import summarize_study15_16
    print()
    summarize_study13.main()
    print("\n== InterPLM, controls, synthetic")
    summarize_study15_16.main()
    import summarize_lownsae
    print("\n== Re-run of the published low-N pipeline")
    summarize_lownsae.main()
    fc = pd.read_csv(R / "floor_coverage.csv")
    print("\n== Share of rare latents below each floor (median over assays): " +
          ", ".join(f"{c[-4:]} {fc[c].median():.3f}" for c in fc.columns if c.startswith("rare")))
    print("\n== Appendix C: sampling and truncation")
    summarize_study13_extra.main()
    margin()
    out = ROOT / "reproduced_tables"
    for sub in ("main_tables", "appendix"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    sys.argv = ["make_tables_r3.py", str(out)]
    print("\n== Tables (values as written)")
    make_tables_r3.main()
    for fn in (make_tables_r3.table_blockval, make_tables_r3.table_sampling,
               make_tables_r3.table_layers, make_tables_r3.table_interplm,
               make_tables_r3.table_lownsae):
        fn(out)
    print(f"\nLaTeX tables written to {out}")


if __name__ == "__main__":
    main()
