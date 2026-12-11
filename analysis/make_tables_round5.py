#!/usr/bin/env python3
"""LaTeX tables of the round-5 analyses (outputs/prereg_round5.md), written to
<paper_dir>/SI/tables.

Same conventions as make_tables_round4.py: a difference is the median over assays of a
per-assay paired difference; intervals are 95% protein-bootstrap intervals. Each table is
written only if its outputs exist, and every value written is printed.

Usage: python make_tables_round5.py <paper_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import analyze_code_ordering as aco
from make_tables_r3 import O, ci, f3
from make_tables_round3 import write
from summarize_round5 import share
from summarize_study13 import contrast

LABEL = {"L1 InterPLM": "InterPLM $L_1$, layer", "Topk ESMC": "ESMC-6B Top-$k$, block",
         "Topk InterProt": "InterProt Top-$k$, layer"}


def table_code_ordering(paper):
    """A1: median R2 and rank of the ten released codes under three conventions."""
    w = aco.load()
    best = {c: w[c].values.argmax(axis=1) for c in aco.CONVS}
    names = list(w["z"].columns)
    rank = {c: w[c].median().rank(ascending=False).astype(int) for c in aco.CONVS}
    spread = float(w["nested"].median().max() - w["nested"].median().min())
    lines = []
    for i, n in enumerate(names):
        fam, L = n.rsplit(" ", 1)
        cells = [f"{LABEL[fam]} {L}"]
        for c in aco.CONVS:
            cells += [f3(w[c][n].median()), str(int(rank[c][n]))]
        cells += [str(int((best[c] == i).sum())) for c in ("z", "nested")]
        print("code_ordering", n, cells)
        lines.append(" & ".join(cells) + " \\\\")
        if i in (2, 6):
            lines.append("\\addlinespace")
    write(paper, "code_ordering",
          "The ten released codes under three scaling conventions, 84 assays, random folds: "
          "median held-out $R^2$, rank among the ten codes, and the number of assays in which "
          "the code has the highest $R^2$ of the ten.",
          "tab:code_ordering", "lrrrrrrrr",
          r"& \multicolumn{2}{c}{$z$-scoring} & \multicolumn{2}{c}{Centring} & "
          r"\multicolumn{2}{c}{Selected} & \multicolumn{2}{c}{Assays where best} \\" "\n"
          r"Released code & $R^2$ & Rank & $R^2$ & Rank & $R^2$ & Rank & $z$-scoring & Selected \\",
          lines,
          "Selected: the convention selected on validation. The values come from the runs "
          "behind Table~\\ref{tab:interplm} of the main text and "
          "Tables~\\ref{tab:layers_conventions} and~\\ref{tab:interprot}; no probe was fitted "
          "for this table. The ten medians under the selected convention lie within "
          f"${spread:.3f}$ of one another, so the order of neighbouring codes carries little "
          "weight.")


def table_magnitude(paper):
    """B1: clipping restricted to cells of frequency and magnitude, released L1 codes."""
    f = O / "round5_study27_wide_r2.csv"
    if not f.exists():
        return
    w = pd.read_csv(f, index_col=0)
    c = pd.read_csv(O / "round5_cells.csv")
    lines = []
    for L in (18, 24, 30):
        k = lambda conv: f"{L}|sae|{conv}"
        rec = lambda conv: w[k(conv)] - w[k("z")]
        g = c[c.layer == L]
        rows = [(f"Rare, ratio {b}", f"zclip_rare_m{i}", g[(g.kind == "rare") & (g.bin == b)].iloc[0])
                for i, b in enumerate(("below 0.01", "0.01 to 0.1", "0.1 to 1", "1 or more"))]
        rows += [("Rare, ratio below 0.1", "zclip_rare_lt0.1", None),
                 ("Rare, ratio below 1", "zclip_rare_lt1", None),
                 ("All rare latents", "zclip_rare", None),
                 ("All common latents", "zclip_common", None)]
        for j, (lab, conv, q) in enumerate(rows):
            cells = [str(L) if j == 0 else "", lab]
            if q is not None:
                cells += [f"{q.latents:,.0f}", f"{100 * q.exceed_share:.0f}", f"{q.factor:.1f}"]
            else:
                cells += ["", "", ""]
            cells.append(ci(contrast(w, k(conv), k("z"))))
            if conv in ("zclip_rare", "zclip_common"):
                cells.append("")
            else:
                s, lo, hi = share(rec(conv), rec("zclip_rare"))
                z2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
                cells.append(f"{z2(s)} {{\\scriptsize$[{z2(lo)},\\ {z2(hi)}]$}}")
            print("magnitude", L, cells)
            lines.append(" & ".join(cells) + " \\\\")
        if L != 30:
            lines.append("\\addlinespace")
    write(paper, "magnitude",
          "Clipping restricted to latents of a given frequency and magnitude, released "
          "InterPLM $L_1$ codes, 84 assays, random folds.",
          "tab:magnitude", "rlrrrll",
          r"Layer & Latents clipped & Latents & Above the fitting maximum (\%) & Factor & "
          r"Clipped $-$ $z$ & Share of the rare-latent recovery \\",
          lines,
          "Rare: nonzero on fewer than 1\\% of the fitting rows. Ratio: the largest "
          "activation of a latent in the fitting rows divided by the median nonzero "
          "activation of the code in the fitting rows. Latents: number of live latents in the "
          "cell, median over assays of the mean over folds. Above the fitting maximum: share "
          "of the latents of the cell that take, on at least one validation or test variant, "
          "a value above their largest fitting value. Factor: median ratio of such a value "
          "to the fitting maximum. Clipped $-$ $z$: change in held-out $R^2$ when the "
          "standardized validation and test values of the latents named are clipped to the "
          "fitting range, median over assays with its 95\\% interval. Share: ratio of that "
          "median to the median for all rare latents, with a 95\\% interval from resampling "
          "proteins; the shares of separate cells need not sum to one.")


def table_size_curve(paper):
    """B3: fitting-size curve."""
    f = O / "round5_study28_wide_r2.csv"
    if not f.exists():
        return
    w = pd.read_csv(f, index_col=0)
    lines = []
    fams = (("esm2_l24", "sae", "$L_1$, layer 24"),
            ("esmc_b60", "preact", "Pre-Top-$k$, block 60"),
            ("esmc_b60", "topk", "Top-$k$, block 60"))
    for a, (fam, rep, lab) in enumerate(fams):
        for j, s in enumerate((48, 96, 192, 384, 0)):
            k = lambda r_, cv: f"{fam}|{r_}|{s}|{cv}"
            cells = [lab if j == 0 else "", "all" if s == 0 else str(s),
                     str(int(w[k(rep, "z")].notna().sum())),
                     f3(w[k("dense", "nested")].median()), f3(w[k(rep, "z")].median()),
                     ci(contrast(w, k("dense", "z"), k(rep, "z"))),
                     ci(contrast(w, k("dense", "center"), k(rep, "center"))),
                     ci(contrast(w, k("dense", "nested"), k(rep, "nested"))),
                     ci(contrast(w, k(rep, "zclip"), k(rep, "z")))]
            print("size_curve", fam, rep, s, cells)
            lines.append(" & ".join(cells) + " \\\\")
        if a != len(fams) - 1:
            lines.append("\\addlinespace")
    write(paper, "size_curve",
          "Held-out $R^2$ against the number of rows used for fitting and validation, 84 "
          "assays, random folds.",
          "tab:size_curve", "lrrrrllll",
          r"Code & Rows & Assays & Dense $R^2$ & Code $R^2$, $z$ & "
          r"Gap, $z$ & Gap, centring & Gap, selected & Clipped $-$ $z$ \\",
          lines,
          "Rows: rows outside the test fold that are used, drawn at random without "
          "replacement, three draws per size; 85\\% of them are fitting rows (40, 81, 163, and "
          "326) and the others validation rows. ``all'' is the design of the main analysis. The test folds are "
          "the same at every size. Assays: assays with at least that many rows outside "
          "every test fold. The $R^2$ of an assay is the mean over the three draws. The codes "
          "are the released InterPLM $L_1$ code of ESM-2 650M layer 24 and the pre-Top-$k$ and "
          "released Top-$k$ codes of ESMC-6B block 60. Dense $R^2$: median $R^2$ of the dense "
          "input of the same model and layer under the selected convention. Gap: dense input "
          "minus code under the convention named. "
          "Differences are medians of per-assay paired differences with 95\\% "
          "protein-bootstrap intervals. Selected: the convention selected on the validation "
          "rows of the fold, which number 8, 15, 29, and 58 at the four reduced sizes. "
          "Clipped $-$ $z$: change of the code when "
          "standardized validation and test values are clipped to the fitting range.")


def main():
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    (paper / "SI/tables").mkdir(parents=True, exist_ok=True)
    for fn in (table_code_ordering, table_magnitude, table_size_curve):
        fn(paper)


if __name__ == "__main__":
    main()
