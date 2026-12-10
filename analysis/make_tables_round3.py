#!/usr/bin/env python3
"""LaTeX tables of the round-3 runs (studies 21 to 24), written to <paper_dir>/SI/tables.

Same conventions as make_tables_r3.py: a gap is the median over assays of a per-assay paired
difference, first-named minus second-named; intervals are 95% protein-bootstrap intervals.
Each table is written only if its outputs exist, and every value written is printed.

Usage: python make_tables_round3.py <paper_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from make_tables_r3 import O, ci, f3
from summarize_round3 import STRICT, load, wide
from summarize_study13 import contrast

HEAD = r"""\begin{table}[htbp]
\centering
\caption{%s}
\label{%s}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{%s}
\toprule
"""
FOOT = r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
%s
\end{minipage}
\end{table}
"""


NARROW = {"l1_seeds", "position_validation"}  # not stretched to the line width


def write(paper, name, caption, label, spec, header, lines, note):
    tex = HEAD % (caption, label, spec) + header + "\n\\midrule\n" + "\n".join(lines) + FOOT % note
    if name in NARROW:
        tex = tex.replace("\\resizebox{\\linewidth}{!}{%\n", "").replace("\\end{tabular}}", "\\end{tabular}")
    (paper / f"SI/tables/{name}.tex").write_text(tex)
    print(f"wrote SI/tables/{name}.tex ({len(lines)} rows)")


def table_l1_position(paper):
    d = load("study21")
    if d is None:
        return
    cols = ["layer", "rep", "conv", "scheme", "fold_seed"]
    w, ws = wide(d, cols), wide(d, cols, "spearman")
    base = f"0|site_aa|nested|{STRICT}|0"
    lines = []
    for L in (18, 24, 30):
        c = lambda rep, conv: f"{L}|{rep}|{conv}|{STRICT}|0"
        cells = [str(L), f3(w[base].median()), f3(w[c("dense", "nested")].median())]
        cells += [f3(w[c("sae", cv)].median()) for cv in ("z", "center", "nested")]
        cells += [ci(contrast(w, c("dense", cv), c("sae", cv))) for cv in ("z", "center", "nested")]
        cells += [f3(contrast(ws, c("dense", cv), c("sae", cv))["med"]) for cv in ("z", "nested")]
        cells.append(ci(contrast(w, c("sae", "zclip_rare"), c("sae", "z"))))
        print("l1_position", L, cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "l1_position",
          "The InterPLM $L_1$ SAEs with positions held out, 84 assays: median held-out $R^2$ and "
          "the median gap between the dense input and the released code.",
          "tab:l1_position", "rrrrrrlllrrl",
          r"& & & \multicolumn{3}{c}{Released code, median $R^2$} & \multicolumn{3}{c}{Dense $-$ code, $R^2$ [95\% CI]} & \multicolumn{2}{c}{Dense $-$ code, $\rho$} & \\" "\n"
          r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}" "\n"
          r"Layer & Site + aa & Dense & $z$ & Centring & Selected & $z$ & Centring & Selected & $z$ & Selected & Clip rare $-$ $z$ \\",
          lines,
          "Folds are five contiguous blocks of sequence positions. The validation set is the "
          "block of latest sites of each training split, cut at a site boundary, so that test, "
          "validation and fitting variants share no site. Site + aa is the one-hot baseline and "
          "Dense is the dense input, both under the selected convention. Clip rare $-$ $z$ is "
          "the change in the $z$-scored code when held-out values of rare latents are clipped "
          "to the fitting range.")


def table_l1_seeds(paper):
    d = load("study21")
    if d is None:
        return
    w = wide(d, ["layer", "rep", "conv", "scheme", "fold_seed"])
    w15 = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    lines = []
    for L in (18, 24, 30):
        cells = [str(L)]
        for conv in ("z", "nested"):
            g = [(w15[f"{L}|dense|{conv}"] - w15[f"{L}|sae|{conv}"]).median()]
            g += [(w[f"{L}|dense|{conv}|random|{s}"] - w[f"{L}|sae|{conv}|random|{s}"]).median()
                  for s in (12, 13)]
            cells += [f3(v) for v in g]
        print("l1_seeds", L, cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "l1_seeds",
          "The InterPLM $L_1$ SAEs under three permutations of the random folds, 84 assays: "
          "median gap in held-out $R^2$ between the dense input and the released code.",
          "tab:l1_seeds", "rrrrrrr",
          r"& \multicolumn{3}{c}{Per-feature $z$} & \multicolumn{3}{c}{Selected on validation} \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
          r"Layer & Seed 11 & Seed 12 & Seed 13 & Seed 11 & Seed 12 & Seed 13 \\",
          lines,
          "Seed 11 is the permutation of the main analysis. The fold assignment and the "
          "validation split both change with the seed.")


CONV_LAB = {"z": "Per-feature $z$", "maxabs": "Max-abs", "zclip": "$z$, validation and test clipped",
            "floor0.10": "Floor, $q=0.10$", "floor0.25": "Floor, $q=0.25$",
            "floor0.50": "Floor, $q=0.50$", "floor0.75": "Floor, $q=0.75$",
            "center": "Centring only", "sup1": "1\\% support, $z$", "sup5": "5\\% support, $z$",
            "binary": "Binarized, $z$", "nested": "Selected on validation"}
CONV_ORDER = ["z", "maxabs", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
              "nested", "sup1", "sup5", "binary"]
BLOCKS = (20, 40, 60, 70)


def layer_frames():
    """Wide R2 and Spearman frames with keys 'block|rep|conv|scheme' for the four ESMC blocks.

    Blocks 20, 40, 70 and every site-disjoint position arm come from study22; the
    random-fold arms of block 60 come from the main analysis (study13, seed 11).
    """
    d = load("study22")
    if d is None:
        return None, None
    out = []
    for metric, f13 in (("r2", "study13_wide_r2.csv"), ("spearman", "study13_wide_rho.csv")):
        w = wide(d, ["layer", "rep", "conv", "scheme"], metric)
        w13 = pd.read_csv(O / f13, index_col=0)
        add = {f"60|{c[:-len('|random|11')]}|random": w13[c] for c in w13.columns
               if c.endswith("|random|11")}
        out.append(w.join(pd.DataFrame(add)))
    return out


def cell(w, a, b=None, fn=None):
    """Median of a column, or the contrast a - b; a dash if an arm was not run."""
    if a not in w or (b is not None and b not in w):
        return "--"
    if b is None:
        return f3(w[a].median())
    return (fn or ci)(contrast(w, a, b))


def table_layers_conventions(paper):
    w, _ = layer_frames()
    if w is None:
        return
    c = lambda L, rep, conv: f"{L}|{rep}|{conv}|random"
    lines = []
    for cv in CONV_ORDER:
        cells = [CONV_LAB[cv]]
        for L in BLOCKS:
            gap = "--"
            if c(L, "dense", cv) in w:
                gap = f3((w[c(L, "dense", cv)] - w[c(L, "topk", cv)]).median())
            cells += [cell(w, c(L, "topk", cv)), gap]
        print("layers_conventions", cv, cells)
        lines.append(" & ".join(cells) + " \\\\")
        if cv == "nested":
            lines.append("\\midrule")
    write(paper, "layers_conventions",
          "The released Top-$k$ code at four blocks of ESMC-6B under twelve scaling conventions, "
          "84 assays, random folds: median held-out $R^2$ of the code and the median gap between "
          "the dense input and the code under the same convention.",
          "tab:layers_conventions", "lrrrrrrrr",
          r"& \multicolumn{2}{c}{Block 20} & \multicolumn{2}{c}{Block 40} & \multicolumn{2}{c}{Block 60} & \multicolumn{2}{c}{Block 70} \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
          r"Convention & Code & Gap & Code & Gap & Code & Gap & Code & Gap \\",
          lines,
          "Code is the median $R^2$ of the released Top-$k$ code. Gap is the median over assays "
          "of dense minus code, both under the convention of the row. The last three "
          "conventions change the feature set of the code and are compared with the dense "
          "input under the same transformation.")


def table_layers_clipping(paper):
    w, _ = layer_frames()
    if w is None:
        return
    c = lambda L, rep, conv: f"{L}|{rep}|{conv}|random"
    lines = []
    for L in BLOCKS:
        draws = []
        for s in range(5):
            rp = "rand_proj" if s == 0 else f"rand_proj_s{s}"
            draws.append((w[c(L, rp, "nested")] - w[c(L, "preact", "nested")]).median())
        eq = contrast(w, c(L, "dense", "nested"), c(L, "preact", "nested"), 0.90)
        cells = [str(L),
                 cell(w, c(L, "topk", "zclip"), c(L, "topk", "z")),
                 cell(w, c(L, "topk", "nested"), c(L, "topk", "z")),
                 cell(w, c(L, "preact", "zclip_rare"), c(L, "preact", "z")),
                 cell(w, c(L, "preact", "zclip_common"), c(L, "preact", "z")),
                 cell(w, c(L, "preact", "nested"), c(L, "preact", "z")),
                 ci(eq),
                 f"{f3(min(draws))} to {f3(max(draws))}"]
        print("layers_clipping", L, cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "layers_clipping",
          "Clipping tests and controls at four blocks of ESMC-6B, 84 assays, random folds: "
          "median paired differences in held-out $R^2$.",
          "tab:layers_clipping", "rlllllll",
          r"& \multicolumn{2}{c}{Top-$k$ code} & \multicolumn{3}{c}{Pre-Top-$k$ code} & & \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}" "\n"
          r"Block & Clipped $-$ $z$ & Selected $-$ $z$ & Rare clipped $-$ $z$ & Common clipped $-$ $z$ & Selected $-$ $z$ & Dense $-$ pre-Top-$k$, selected & Random $-$ pre-Top-$k$ \\",
          lines,
          "Clipped: held-out values are clipped to the range seen in the fitting data, for "
          "all latents, for rare latents only, or for common latents only. Intervals are 95\\% "
          "protein-bootstrap intervals, except for dense minus pre-Top-$k$ under the selected "
          "convention, where the 90\\% interval used by the equivalence test is given. The last "
          "column is the range, over five draws of the rectified random projection, of the "
          "median difference to the pre-Top-$k$ code under the selected convention.")


def table_layers_position(paper):
    w, ws = layer_frames()
    if w is None:
        return
    lines = []
    for L in BLOCKS:
        for cv in ("z", "center", "nested"):
            c = lambda rep: f"{L}|{rep}|{cv}|{STRICT}"
            cells = [str(L) if cv == "z" else "", CONV_LAB[cv]]
            cells += [f3(w[c(rep)].median()) for rep in ("dense", "preact", "topk")]
            cells += [ci(contrast(w, c("zscored"), c("preact"))), ci(contrast(w, c("preact"), c("topk"))),
                      ci(contrast(w, c("dense"), c("topk"))),
                      f3(contrast(ws, c("dense"), c("topk"))["med"])]
            print("layers_position", L, cv, cells)
            lines.append(" & ".join(cells) + " \\\\")
        if L != BLOCKS[-1]:
            lines.append("\\addlinespace")
    base = f3(w[f"0|site_aa|nested|{STRICT}"].median())
    write(paper, "layers_position",
          "Positions held out at four blocks of ESMC-6B, 84 assays: medians of held-out $R^2$ "
          "and of paired differences.",
          "tab:layers_position", "rlrrrlllr",
          r"& & \multicolumn{3}{c}{Median $R^2$} & \multicolumn{3}{c}{Median paired difference in $R^2$ [95\% CI]} & \\" "\n"
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
          r"Block & Convention & Dense & Pre-Top-$k$ & Top-$k$ & Encoding & Top-$k$ & Dense $-$ Top-$k$ & Dense $-$ Top-$k$, $\rho$ \\",
          lines,
          "Folds are five contiguous blocks of sequence positions, and the validation set is the "
          "block of latest sites of each training split, cut at a site boundary. Encoding is the "
          "per-token standardized input minus the pre-Top-$k$ code; Top-$k$ is the pre-Top-$k$ "
          f"code minus the released code. The site plus amino-acid baseline has a median $R^2$ of {base} "
          "under the selected convention.")


def table_position_validation(paper):
    """Block 60: the validation block in store order against the site-disjoint block."""
    w, _ = layer_frames()
    if w is None:
        return
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    lines = []
    for rep, name in (("dense", "Dense"), ("zscored", "Standardized input"),
                      ("preact", "Pre-Top-$k$"), ("topk", "Top-$k$")):
        cells = [name]
        for cv in ("z", "center", "nested"):
            old, new = w13[f"{rep}|{cv}|position|11"], w[f"60|{rep}|{cv}|{STRICT}"]
            cells += [f3(old.median()), f3(new.median())]
        print("position_validation", rep, cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "position_validation",
          "Block 60 with positions held out, 84 assays: median held-out $R^2$ with the "
          "validation block taken in store order and with the site-disjoint validation block.",
          "tab:position_validation", "lrrrrrr",
          r"& \multicolumn{2}{c}{Per-feature $z$} & \multicolumn{2}{c}{Centring only} & \multicolumn{2}{c}{Selected} \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
          r"Representation & Store order & Site-disjoint & Store order & Site-disjoint & Store order & Site-disjoint \\",
          lines,
          "The test folds are the same in both designs. The validation block differs between "
          "them in most assays, because the site-disjoint block is cut at a site boundary and "
          "not at exactly 15\\% of the variants; the median absolute change per assay is given in "
          "the text.")


def table_nested_k(paper):
    d = load("study23")
    if d is None:
        return
    f = d[d.kind == "fixed"]
    w = f.assign(key=f.k.astype(str) + "|" + f.conv).pivot_table(index="assay", columns="key", values="r2")
    nk = d[d.kind == "nested_k"]
    wn = nk.pivot_table(index="assay", columns="conv", values="r2")
    ks = [1, 4, 16, 64, 256, 512, 1024, 4096, 16384]
    lines = []
    for cv in ("z", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center", "nested"):
        big = tot = 0
        for srow in nk[nk.conv == cv].picks:
            sel = [int(x.split("|")[0]) for x in srow.split(";")]
            tot += len(sel)
            big += sum(v >= 1024 for v in sel)
        cells = [CONV_LAB[cv]] + [f3(w[f"{kk}|{cv}"].median()) for kk in ks]
        cells += [f3(wn[cv].median()), f"{big / tot:.2f}"]
        print("nested_k", cv, cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "nested_k",
          "The number of retained latents $k$ crossed with the scaling convention at block 60, "
          "84 assays, random folds: median held-out $R^2$ at fixed $k$, and with $k$ selected "
          "on validation inside each fold.",
          "tab:nested_k", "l" + "r" * (len(ks) + 2),
          r"& \multicolumn{" + str(len(ks)) + r"}{c}{Fixed $k$} & \multicolumn{2}{c}{$k$ selected on validation} \\" "\n"
          r"\cmidrule(lr){2-" + str(len(ks) + 1) + r"}\cmidrule(lr){" + str(len(ks) + 2) + "-" + str(len(ks) + 3) + "}\n"
          "Convention & " + " & ".join(f"{kk:,}".replace(",", "{,}") for kk in ks)
          + r" & $R^2$ & Share $k\geq1{,}024$ \\",
          lines,
          "$k=64$ is the released code and $k=16{,}384$ is the full pre-Top-$k$ code. In the "
          "last row the convention is selected on validation; in its last two columns $k$ and "
          "the convention are selected jointly. Share is the fraction of folds in which the "
          "selected $k$ was at least 1,024. The sweep was run at $k=1,2,4,\\dots,4{,}096$ and "
          "$16{,}384$; every second value is shown up to 256.")


def table_tests(paper):
    f = O / "round3_tests.csv"
    if not f.exists():
        return
    from make_tables_r3 import fp
    t = pd.read_csv(f)
    lines = []
    for r in t.itertuples():
        name = r.test
        for a, b in (("E1 L1 layer", "InterPLM, ESM-2 layer"), ("E2 block", "ESMC-6B, block"),
                     ("E4:", "ESMC-6B, block 60:"), ("E7 layer", "InterProt, ESM-2 layer"),
                     (", nested", ", selected convention"), ("pre-Top-k", "pre-Top-$k$"),
                     ("Top-k", "Top-$k$"), ("L1 code", "$L_1$ code"), ("under z", "under $z$"),
                     ("nested-k", "nested-$k$"), ("k = 64", "$k=64$")):
            name = name.replace(a, b)
        print("tests", r.test, r.p, r.p_holm)
        lines.append(f"{name} & {fp(r.p)} & {fp(r.p_holm)} \\\\")
    write(paper, "multiplicity_added",
          "Tests added in revision: exact two-sided sign tests over 73 proteins, with Holm "
          "correction within this family. The 13 tests of Table~\\ref{tab:multiplicity} are a "
          "separate family and are unchanged.",
          "tab:multiplicity_added", "lrr",
          r"Test & $p$ & Holm $p$ \\", lines,
          "Each test compares the two named quantities by the sign of their paired difference, "
          "averaged within proteins.")


def table_interprot(paper):
    d = load("study24")
    if d is None:
        return
    w = wide(d, ["layer", "rep", "conv", "scheme"])
    lines, pos = [], []
    for L in sorted(d.layer.unique()):
        c = lambda rep, conv, sch="random": f"{L}|{rep}|{conv}|{sch}"
        g = d[(d.layer == L) & (d.scheme == "random") & (d.conv == "z") & (d.rep == "topk")]
        cells = [str(L), f"{g.d_live.median():,.0f}", f"{g.d_rare.median():,.0f}",
                 f3(w[c("dense", "nested")].median()),
                 f3(w[c("preact", "z")].median()), f3(w[c("preact", "nested")].median())]
        cells += [f3(w[c("topk", cv)].median()) for cv in ("z", "maxabs", "center", "nested")]
        cells += [ci(contrast(w, c("dense", "z"), c("topk", "z"))),
                  ci(contrast(w, c("dense", "nested"), c("topk", "nested"))),
                  ci(contrast(w, c("topk", "zclip"), c("topk", "z"))),
                  ci(contrast(w, c("preact", "zclip_rare"), c("preact", "z")))]
        print("interprot", L, int(w[c("dense", "z")].notna().sum()), cells)
        lines.append(" & ".join(cells) + " \\\\")
        for cv in ("z", "center", "nested"):
            q = lambda rep: c(rep, cv, STRICT)
            cells = [str(L) if cv == "z" else "", CONV_LAB[cv]]
            cells += [f3(w[q(rep)].median()) for rep in ("dense", "preact", "topk")]
            cells += [ci(contrast(w, q("dense"), q("preact"))), ci(contrast(w, q("dense"), q("topk")))]
            print("interprot_position", L, cv, cells)
            pos.append(" & ".join(cells) + " \\\\")
        pos.append("\\addlinespace")
    pos.pop()
    write(paper, "interprot",
          "The InterProt Top-$k$ SAEs on ESM-2 650M ($k=128$, 4,096 latents), 84 assays, random "
          "folds: median held-out $R^2$ and median paired differences.",
          "tab:interprot", "rrrrrrrrrrllll",
          r"& \multicolumn{2}{c}{Top-$k$ code} & & \multicolumn{2}{c}{Pre-Top-$k$, $R^2$} & \multicolumn{4}{c}{Top-$k$ code, median $R^2$} & \multicolumn{2}{c}{Dense $-$ Top-$k$ [95\% CI]} & \multicolumn{2}{c}{Clipping [95\% CI]} \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}" "\n"
          r"Layer & Live & Rare & Dense & $z$ & Selected & $z$ & Max-abs & Centring & Selected & $z$ & Selected & Top-$k$, clipped $-$ $z$ & Pre-Top-$k$, rare clipped $-$ $z$ \\",
          lines,
          "Live and rare are medians over assays of the number of latents of the Top-$k$ code "
          "that are nonzero on at least one variant and on fewer than 1\\% of the variants. "
          "Dense is the dense input under the selected convention. The pre-Top-$k$ code is "
          "the rectified encoder output before the $k$ largest entries are kept.")
    write(paper, "interprot_position",
          "The InterProt Top-$k$ SAEs with positions held out, 84 assays: medians of held-out "
          "$R^2$ and of paired differences.",
          "tab:interprot_position", "rlrrrll",
          r"& & \multicolumn{3}{c}{Median $R^2$} & \multicolumn{2}{c}{Median paired difference [95\% CI]} \\" "\n"
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}" "\n"
          r"Layer & Convention & Dense & Pre-Top-$k$ & Top-$k$ & Dense $-$ pre-Top-$k$ & Dense $-$ Top-$k$ \\",
          pos,
          "Folds and validation block as in Table~\\ref{tab:layers_position}.")


def table_ranking(paper):
    """Primary comparison of the two-objective ranking analysis under three conventions (E6b)."""
    runs = (("Per-feature $z$", "z"), ("Centring only", "center"), ("Floor, $q=0.25$", "floor025"))
    frames = {}
    for name, tag in runs:
        f = O.parent / f"outputs_s9_{tag}" / "statistics_primary.csv"
        if not f.exists():
            print(f"ranking: {f} missing, table not written")
            return
        frames[tag] = (pd.read_csv(f).set_index("dataset"),
                       pd.read_csv(f.with_name("feature_groups.csv")))
    lib = {"kras": "KRAS", "oxda": "OXDA", "pten": "PTEN", "rbd": "RBD"}
    pct = lambda x: f"{100 * x:.2f}"
    sgn = lambda x: f"${100 * x:+.2f}$"
    lines = []
    for ds in ("kras", "oxda", "pten", "rbd"):
        for i, (name, tag) in enumerate(runs):
            r = frames[tag][0].loc[ds]
            g = frames[tag][1]
            g = g[(g.dataset == ds) & (g.representation == "sae") & (g.tau_quantile == 0.90)]
            cells = [lib[ds] if i == 0 else "", name, pct(r.mean_baseline), pct(r.mean_method),
                     f"{sgn(r.mean_difference)} {{\\scriptsize$[{100 * r.ci_low:+.2f},\\ {100 * r.ci_high:+.2f}]$}}",
                     str(int(r.n_seeds_tied)), f"{r.p_exact:.2f}", f"{r.p_holm:.2f}",
                     f"{g.n_shared_positive.mean():.1f}", f"{g.n_antagonistic.mean():.1f}"]
            print("ranking", ds, tag, cells)
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines.pop()
    write(paper, "ranking_scaling",
          "The primary comparison of the two-objective ranking analysis (Section~\\ref{app:mo}) "
          "under three scaling conventions: joint top-decile precision at $K=24$ in per cent, "
          "mean over 20 splits, SAE-FeatureBoost against objective-only ranking.",
          "tab:ranking_scaling", "llrrlrrrrr",
          "Library & Scaling & Objective-only & SAE-FeatureBoost & Difference [95\\% CI] & Tied & "
          "$p$ & Holm $p$ & Shared-positive & Antagonistic \\\\",
          lines,
          "Tied is the number of the 20 splits in which the two rankings have the same precision. "
          "$p$ is the exact sign-flip test and Holm $p$ its correction over the four libraries "
          "within a convention. The last two columns are the mean numbers of latents in the "
          "shared-positive and antagonistic groups at the 0.90 quantile; the groups are "
          "redefined under each convention. The $z$-scored rows reproduce the values of Section~\\ref{app:mo}.")


def main():
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    (paper / "SI/tables").mkdir(parents=True, exist_ok=True)
    for fn in (table_l1_position, table_l1_seeds, table_layers_conventions, table_layers_clipping,
               table_layers_position, table_position_validation, table_nested_k, table_interprot,
               table_tests, table_ranking):
        fn(paper)


if __name__ == "__main__":
    main()
