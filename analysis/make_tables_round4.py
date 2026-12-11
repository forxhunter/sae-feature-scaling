#!/usr/bin/env python3
"""LaTeX tables of the round-4 analyses (outputs/prereg_round4.md), written to
<paper_dir>/SI/tables.

Same conventions as make_tables_round3.py: a difference is the median over assays of a
per-assay paired difference; intervals are 95% protein-bootstrap intervals. Each table is
written only if its outputs exist, and every value written is printed.

Usage: python make_tables_round4.py <paper_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from make_tables_r3 import O, ci, f3
from make_tables_round3 import write
from summarize_study13 import contrast


def table_l1_cut(paper):
    """E8: the released InterPLM code and the same code cut to its 64 largest latents."""
    w = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    d = pd.concat([pd.read_csv(p) for p in sorted((O / "study15").glob("*.csv"))],
                  ignore_index=True)
    lines = []
    for L in (18, 24, 30):
        for rep, lab in (("sae", "Released code"), ("sae_topk", "Cut to 64 per residue")):
            g = d[(d.layer == L) & (d.rep == rep) & (d.conv == "z")]
            cells = [str(L) if rep == "sae" else "", lab,
                     f"{g.d_rare.median():,.0f}", f"{g.max_test_z.median():,.0f}",
                     f3(w[f"{L}|{rep}|z"].median()),
                     ci(contrast(w, f"{L}|{rep}|zclip", f"{L}|{rep}|z")),
                     f3(w[f"{L}|{rep}|nested"].median()),
                     ci(contrast(w, f"{L}|dense|nested", f"{L}|{rep}|nested"))]
            print("l1_cut", L, rep, cells)
            lines.append(" & ".join(cells) + " \\\\")
        if L != 30:
            lines.append("\\addlinespace")
    write(paper, "l1_cut",
          "The released InterPLM $L_1$ codes and the same codes cut to the 64 largest latents "
          "at each residue, 84 assays, random folds.",
          "tab:l1_cut", "rlrrrlrl",
          r"Layer & Code & Rare latents & Largest $|z|$ & $R^2$, $z$ & Clipped $-$ $z$ & "
          r"$R^2$, selected & Dense $-$ code, selected \\",
          lines,
          "Rare latents: latents that are nonzero on fewer than 1\\% of the variants of an "
          "assay, median over assays. Largest $|z|$: the largest standardized value among "
          "the test variants, median over assays. Clipped $-$ $z$: the change in held-out "
          "$R^2$ when the standardized validation and test values are clipped to the range "
          "of the fitting variants. Selected: the convention selected on validation. The cut "
          "keeps the values of the 64 largest latents of the released code at the mutated "
          "residue and sets the others to zero; it uses no outcome data.")


def table_position_clipping(paper):
    """E9: clipping with positions held out for the seven Top-k SAEs."""
    from make_tables_round3 import layer_frames
    from summarize_round3 import STRICT
    f = O / "round4_study25_wide_r2.csv"
    if not f.exists():
        return
    w = pd.read_csv(f, index_col=0)
    wl, _ = layer_frames()
    wi = pd.read_csv(O / "round3_study24_wide_r2.csv", index_col=0)
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    lines = []
    for fam, L, lab in (("esmc", 20, "ESMC-6B, block 20"), ("esmc", 40, "ESMC-6B, block 40"),
                        ("esmc", 60, "ESMC-6B, block 60"), ("esmc", 70, "ESMC-6B, block 70"),
                        ("interprot", 16, "InterProt, layer 16"),
                        ("interprot", 24, "InterProt, layer 24"),
                        ("interprot", 32, "InterProt, layer 32")):
        ref = (wl if fam == "esmc" else wi).reindex(w.index)
        k = lambda rep, c: f"{fam}|{L}|{rep}|{c}"
        if fam == "esmc" and L == 60:
            rnd = contrast(w13, "topk|zclip|random|11", "topk|z|random|11")
        else:
            rnd = contrast(ref, f"{L}|topk|zclip|random", f"{L}|topk|z|random")
        j = pd.DataFrame({"dense": ref[f"{L}|dense|z|{STRICT}"],
                          "dense_c": ref[f"{L}|dense|center|{STRICT}"],
                          "cen": ref[f"{L}|topk|center|{STRICT}"],
                          "z": w[k("topk", "z")], "clip": w[k("topk", "zclip")],
                          "pz": w[k("preact", "z")], "pclip": w[k("preact", "zclip")]})
        cells = [lab, f3(rnd["med"]),
                 ci(contrast(w, k("topk", "zclip"), k("topk", "z"))),
                 ci(contrast(w, k("topk", "zclip_rare"), k("topk", "z"))),
                 f3(contrast(j, "dense", "z")["med"]), f3(contrast(j, "dense", "clip")["med"]),
                 f3(contrast(j, "dense_c", "cen")["med"]),
                 ci(contrast(w, k("preact", "zclip"), k("preact", "z"))),
                 f3(contrast(j, "dense", "pz")["med"]), f3(contrast(j, "dense", "pclip")["med"])]
        print("position_clipping", cells)
        lines.append(" & ".join(cells) + " \\\\")
        if (fam, L) == ("esmc", 70):
            lines.append("\\addlinespace")
    write(paper, "position_clipping",
          "Clipping of standardized held-out values with positions held out, for the seven "
          "Top-$k$ SAEs, 84 assays.",
          "tab:position_clipping", "lrllrrrlrr",
          r"& \multicolumn{6}{c}{Released Top-$k$ code} & \multicolumn{3}{c}{Pre-Top-$k$ code} \\" "\n"
          r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}" "\n"
          r"& Random & \multicolumn{2}{c}{Clipped $-$ $z$, positions held out} & "
          r"\multicolumn{3}{c}{Dense $-$ code} & Clipped $-$ $z$ & \multicolumn{2}{c}{Dense $-$ code} \\" "\n"
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){9-10}" "\n"
          r"SAE & folds & All latents & Rare latents only & $z$ & Clipped & Centring & "
          r"All latents & $z$ & Clipped \\",
          lines,
          "Clipped $-$ $z$: the change in held-out $R^2$ of the $z$-scored code when its "
          "standardized validation and test values are clipped to the range of the fitting "
          "variants, for all latents or for the rare latents only. ``Random folds'' gives the "
          "same change under random folds, from Tables~\\ref{tab:controls}, "
          "\\ref{tab:layers_clipping}, and~\\ref{tab:interprot}. Dense $-$ code: median "
          "paired difference between the dense input and the code with positions held out, "
          "with the code under $z$-scoring, under $z$-scoring with clipping, and under "
          "centring; the dense input is $z$-scored in the first two and centred in the third.")


def table_residue_probes(paper):
    """E10: per-residue secondary-structure probes, grid of the plan and extended grid."""
    fs = O / "study26_summary.csv"
    if not fs.exists() or not (O / "study26_wide_summary.csv").exists():
        return
    V = {n: pd.read_csv(O / f"{n}_summary.csv") for n in ("study26", "study26_wide")}
    D = {n: pd.read_csv(O / f"{n}_diffs.csv") for n in ("study26", "study26_wide")}
    a3 = lambda x: f"{x:.3f}"

    def val(name, which, size, rep, conv, metric="acc"):
        v = V[name]
        g = v[(v.which == which) & (v.metric == metric) & (v["size"] == size) & (v.rep == rep)
              & (v.conv == conv)]
        return float(g.value.iloc[0])

    def dif(name, which, size, rep, contrast_name, metric="acc"):
        d = D[name]
        g = d[(d.which == which) & (d.metric == metric) & (d["size"] == size) & (d.rep == rep)
              & (d.contrast == contrast_name)].iloc[0]
        return f"{f3(g.value)} {{\\scriptsize$[{f3(g.lo)[1:-1]},\\ {f3(g.hi)[1:-1]}]$}}"

    labs = {"dense": "Dense input", "l1": "$L_1$ code", "topk": "Top-$k$ code",
            "preact": "Pre-Top-$k$ code"}
    lines = []
    for size in (10, 30, 100, 300, 1000):
        for i, rep in enumerate(("dense", "l1", "topk", "preact")):
            cells = [f"{size:,}" if i == 0 else "", labs[rep]]
            cells += [a3(val("study26", "selected", size, rep, c)) for c in ("none", "z", "zclip", "maxabs")]
            cells += [dif("study26", "selected", size, rep, "z-none")]
            cells += [a3(val("study26_wide", "selected", size, rep, c)) for c in ("none", "z")]
            cells += [dif("study26_wide", "selected", size, rep, "z-none")]
            cells += [a3(val("study26", "default", size, rep, c)) for c in ("none", "z")]
            cells += [dif("study26", "default", size, rep, "z-none")]
            print("residue_probes", size, rep, cells)
            lines.append(" & ".join(cells) + " \\\\")
        if size != 1000:
            lines.append("\\addlinespace")
    write(paper, "residue_probes",
          "Three-state secondary-structure probes on layer 24 of ESM-2 650M: accuracy on "
          "CB513 by number of training proteins, mean over three draws.",
          "tab:residue_probes", "rlrrrrlrrlrrl",
          r"& & \multicolumn{5}{c}{$C$ selected, grid of the plan} & "
          r"\multicolumn{3}{c}{$C$ selected, extended grid} & \multicolumn{3}{c}{$C=1$} \\" "\n"
          r"\cmidrule(lr){3-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}" "\n"
          r"Proteins & Representation & None & $z$ & $z$, clipped & Max-abs & $z$ $-$ none & "
          r"None & $z$ & $z$ $-$ none & None & $z$ & $z$ $-$ none \\",
          lines,
          "None: no scaling, which with an unpenalized intercept is the same model as "
          "centring alone. $z$: per-feature standardization on the training residues. "
          "$z$, clipped: the same fit with validation and test values clipped to the range "
          "of the training residues. Grid of the plan: $C$ from $10^{-4}$ to $10^{2}$; "
          "extended grid: $C$ from $10^{-8}$ to $10^{2}$, added after the first results. "
          "The $L_1$ code is the released InterPLM code; the Top-$k$ and pre-Top-$k$ codes "
          "are those of the InterProt SAE. Intervals are 95\\% bootstrap intervals over "
          "the test proteins. The largest class holds $42.7\\%$ of the test residues.")


def table_tests_round4(paper):
    """Third Holm family: the sign tests of the cut L1 code and of clipping with positions held out."""
    f = O / "round4_tests.csv"
    if not f.exists():
        return
    from make_tables_r3 import fp
    t = pd.read_csv(f)
    lines = []
    for r in t.itertuples():
        name = r.test
        for a, b in (("E8 L1 layer", "InterPLM, ESM-2 layer"), ("E9 ESMC-6B block", "ESMC-6B, block"),
                     ("E9 InterProt layer", "InterProt, ESM-2 layer"),
                     ("the topk code", "the released Top-$k$ code"),
                     ("the preact code", "the pre-Top-$k$ code"), ("under z", "under $z$")):
            name = name.replace(a, b)
        print("tests4", r.test, r.p, r.p_holm)
        lines.append(f"{name} & {fp(r.p)} & {fp(r.p_holm)} \\\\")
    write(paper, "multiplicity_round4",
          "Tests of Sections~\\ref{app:l1_cut} and~\\ref{app:position_clipping}: exact two-sided sign tests over 73 proteins, "
          "with Holm correction within this family.",
          "tab:multiplicity_round4", "lrr",
          r"Test & $p$ & Holm $p$ \\", lines,
          "Each test compares the two named quantities by the sign of their paired difference, "
          "averaged within proteins. The cut code is the released InterPLM code with the 64 "
          "largest latents kept at each residue.")


def main():
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    (paper / "SI/tables").mkdir(parents=True, exist_ok=True)
    for fn in (table_l1_cut, table_position_clipping, table_residue_probes,
               table_tests_round4):
        fn(paper)


if __name__ == "__main__":
    main()
