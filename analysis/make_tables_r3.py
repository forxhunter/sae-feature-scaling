#!/usr/bin/env python3
"""LaTeX tables of the revised manuscript from study13/study14 outputs.

Sign convention everywhere: a cost or gap is the median over assays of a per-assay paired
difference, first-named minus second-named representation, in held-out R^2 (or Spearman),
so a positive value means the second-named one is worse. Intervals are 95% protein-bootstrap
intervals of the median. Prints every value it writes.

Usage: python make_tables_r3.py <paper_dir>
"""
from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_study13 import contrast

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))


def f3(x, sign=True):
    d = Decimal(repr(float(x))).quantize(Decimal("1e-12"), rounding=ROUND_HALF_UP)
    s = f"{d.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):.3f}"
    return f"${'+' if sign and not s.startswith('-') else ''}{s}$"


def ci(r):
    lo, hi = f3(r["lo"])[1:-1], f3(r["hi"])[1:-1]
    return f"{f3(r['med'])} {{\\scriptsize$[{lo},\\ {hi}]$}}"


def fp(p):
    if p >= 0.01:
        return f"{p:.2f}"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def k(r, c, scheme="random", seed=11):
    return f"{r}|{c}|{scheme}|{seed}"


LAB = {"z": "Per-feature $z$", "maxabs": "Max-abs", "zclip": "$z$, validation and test clipped",
       "floor0.10": "Floor, $q=0.10$", "floor0.25": "Floor, $q=0.25$",
       "floor0.50": "Floor, $q=0.50$", "floor0.75": "Floor, $q=0.75$",
       "center": "Centring only", "sup1": "1\\% support, $z$", "sup5": "5\\% support, $z$",
       "binary": "Binarized, $z$", "nested": "Selected on validation"}
ORDER = ["z", "maxabs", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
         "nested", "sup1", "sup5", "binary"]


def table_stages(w, paper):
    rows = [("Per-token standardization: $\\mathbf{h}-\\mathbf{t}$", "dense", "zscored"),
            ("Encoding: $\\mathbf{t}-\\mathbf{u}$", "zscored", "preact"),
            ("Top-$k$: $\\mathbf{u}-\\mathbf{a}$", "preact", "topk"),
            ("Dense input $-$ Top-$k$ code: $\\mathbf{h}-\\mathbf{a}$", "dense", "topk"),
            ("Random projection $-$ pre-Top-$k$ code", "rand_proj", "preact")]
    lines = []
    for lab, a, b in rows:
        rz, rn = contrast(w, k(a, "z"), k(b, "z")), contrast(w, k(a, "nested"), k(b, "nested"))
        print("stages", lab, rz["med"], rn["med"], rn["lo"], rn["hi"], rn["wp"])
        lines.append(f"{lab} & {ci(rz)} & {ci(rn)} & {rn['wp']}/{rn['np_']} \\\\")
        if lab.startswith("Top"):
            lines.append("\\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{Median paired differences in held-out $R^2$ over 84 assays, under per-feature $z$-scoring and under the convention selected on validation.}
\label{tab:stages}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lllr}
\toprule
Difference in held-out $R^2$ & Per-feature $z$ & Selected on validation & Proteins $>0$ (selected) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Each row is $R^2$ of the first-named representation minus $R^2$ of the second ($\mathbf{h}$ dense input, $\mathbf{t}$ per-token standardized input, $\mathbf{u}$ pre-Top-$k$ code, $\mathbf{a}$ Top-$k$ code; Equation~\eqref{eq:encoder}). The first three rows are the costs of the encoder steps. Positive values mean the second-named representation has lower $R^2$; a negative Top-$k$ cost is an apparent gain from Top-$k$. Entries are medians of per-assay differences with 95\% protein-bootstrap intervals; medians of the two step costs need not sum to the median of the net gap. ``Proteins $>0$'' counts proteins (of 73) with a positive mean difference under the selected convention.
\end{minipage}
\end{table}
"""
    (paper / "main_tables/stages.tex").write_text(tex)


def table_matrix(w, paper, name="matrix", metric="$R^2$", label="tab:matrix"):
    lines = []
    for c in ORDER:
        enc = contrast(w, k("zscored", c), k("preact", c))
        tk = contrast(w, k("preact", c), k("topk", c))
        dt = contrast(w, k("dense", c), k("topk", c))
        rl = contrast(w, k("rand_proj", c), k("preact", c))
        meds = [w[k(r, c)].median() for r in ("dense", "zscored", "preact", "topk")]
        print(name, c, [round(m, 4) for m in meds], enc["med"], tk["med"], dt["med"], rl["med"])
        lines.append(f"{LAB[c]} & " + " & ".join(f3(m) for m in meds) +
                     f" & {ci(enc)} & {ci(tk)} & {ci(dt)} & {ci(rl)} \\\\")
        if c in ("maxabs", "nested"):
            lines.append("\\midrule")
    tex = rf"""\begin{{table}}[t]
\centering
\caption{{Each representation under each scaling convention, 84 assays, held-out {metric}: medians of levels (left) and of paired differences (right).}}
\label{{{label}}}
\small
\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrllll}}
\toprule
& \multicolumn{{4}}{{c}}{{Median {metric}}} & \multicolumn{{4}}{{c}}{{Median paired difference [95\% CI]}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-9}}
Convention & $\mathbf{{h}}$ & $\mathbf{{t}}$ & $\mathbf{{u}}$ & $\mathbf{{a}}$ & Encoding $\mathbf{{t}}-\mathbf{{u}}$ & Top-$k$ $\mathbf{{u}}-\mathbf{{a}}$ & $\mathbf{{h}}-\mathbf{{a}}$ & Random $-\,\mathbf{{u}}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Every convention is applied to every representation, including the dense input. ``Encoding'' and ``Top-$k$'' are the step costs of Table~\ref{tab:stages}. The first two conventions do not bound the scale of rare latents; the others do. ``Validation and test clipped'' limits the standardized validation and test values of every latent to the range of its fitting values. ``Selected on validation'' chooses, within each fold, among $z$-scoring, the four floors, and centring by validation $R^2$, together with the penalty. Intervals are 95\% protein-bootstrap intervals of the median.
\end{minipage}
\end{table}
"""
    (paper / f"main_tables/{name}.tex").write_text(tex)


def table_reductions(w, paper):
    lab = {"global_thresh": "Global magnitude threshold", "pca_64": "PCA, rank 64",
           "random_k": "Random 64 coordinates per variant",
           "rand_proj_topk": "Random projection, then Top-$k$"}
    lines = []
    for arm in lab:
        cells = []
        for c in ("z", "floor0.25", "center"):
            r = contrast(w, k("topk", c), k(arm, c))
            print("reduction", arm, c, r["med"], r["lo"], r["hi"], r["wp"], r["p"])
            cells.append(f"{ci(r)} & {r['wp']}/{r['np_']}")
        lines.append(f"{lab[arm]} & " + " & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[t]
\centering
\caption{Top-$k$ code minus other reductions of the same pre-Top-$k$ matrix (or of the random projection), median paired difference in held-out $R^2$ over 84 assays.}
\label{tab:reductions}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrlrlr}
\toprule
& \multicolumn{2}{c}{Per-feature $z$} & \multicolumn{2}{c}{Floor, $q=0.25$} & \multicolumn{2}{c}{Centring only} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Alternative & Difference [95\% CI] & Proteins & Difference [95\% CI] & Proteins & Difference [95\% CI] & Proteins \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Positive values mean Top-$k$ is ahead. Each alternative is matched to Top-$k$ on one budget: the global threshold on the total number of nonzero entries, random retention on the number per variant, PCA on rank. ``Random projection, then Top-$k$'' keeps the 64 largest entries of the rectified random projection, so it differs from the released code only in the dictionary. ``Proteins'' counts the 73 proteins on which Top-$k$ is ahead. The global threshold and PCA in this table are fitted on all rows of an assay without using outcomes; Table~\ref{tab:controls} gives both fitted within each fold. PCA is applied to the column-centred pre-Top-$k$ matrix before any scaling, and the 64 scores are then scaled under each convention.
\end{minipage}
\end{table}
"""
    (paper / "main_tables/reductions.tex").write_text(tex)


def strict_position_frames():
    """Block-60 position-held-out arms with the site-disjoint validation block (study22).

    Columns are renamed to the keys of the main analysis, k(rep, conv, "position"), so that
    table_position reads them as it read the store-order arms of study13.
    """
    d = pd.concat([pd.read_csv(p) for p in sorted((O / "study22").glob("*.csv"))], ignore_index=True)
    d = d[(d.scheme == "position_strict") & d.layer.isin([0, 60])]
    d = d.assign(key=d.rep + "|" + d.conv + "|position|11")
    return (d.pivot_table(index="assay", columns="key", values="r2"),
            d.pivot_table(index="assay", columns="key", values="spearman"))


def table_position(wr, ws, paper):
    wr, ws = strict_position_frames()
    lines = []
    for metric, w in (("$R^2$", wr), ("Spearman", ws)):
        for c in ("z", "floor0.25", "center", "nested"):
            meds = [w[k(r, c, "position")].median() for r in ("site_aa", "dense", "preact", "topk")]
            enc = contrast(w, k("zscored", c, "position"), k("preact", c, "position"))
            tk = contrast(w, k("preact", c, "position"), k("topk", c, "position"))
            dt = contrast(w, k("dense", c, "position"), k("topk", c, "position"))
            rl = contrast(w, k("rand_proj", c, "position"), k("preact", c, "position"))
            print("position", metric, c, [round(m, 4) for m in meds], enc["med"], tk["med"],
                  dt["med"], rl["med"])
            lines.append(f"{metric} & {LAB[c]} & " + " & ".join(f3(m) for m in meds) +
                         f" & {ci(enc)} & {ci(tk)} & {ci(dt)} & {ci(rl)} \\\\")
        if metric == "$R^2$":
            lines.append("\\midrule")
    tex = r"""\begin{table}[t]
\centering
\caption{Position-held-out folds, 84 assays: medians of levels and of paired differences.}
\label{tab:position}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrllll}
\toprule
& & \multicolumn{4}{c}{Median} & \multicolumn{4}{c}{Median paired difference [95\% CI]} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Metric & Convention & Site + aa & Dense & Pre-Top-$k$ & Top-$k$ & Encoding & Top-$k$ & Dense $-$ Top-$k$ & Random $-$ pre-Top-$k$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Folds are five contiguous blocks of sequence positions. The validation set is the block of latest sites of each training split, cut at the site boundary nearest to 15\% of its variants, so that test, validation and fitting variants share no site. ``Site + aa'' is ridge on one-hot site and substituted amino acid; under random folds it reaches a median $R^2$ of $0.433$. Differences follow Table~\ref{tab:stages}, with 95\% protein-bootstrap intervals.
\end{minipage}
\end{table}
"""
    (paper / "main_tables/position.tex").write_text(tex)


def table_family(paper):
    f = pd.read_csv(O / "study13_family.csv")
    lines = []
    for r in f.itertuples():
        claim = r.claim.replace("Top-k", "Top-$k$").replace("pre-Top-$k$", "pre-Top-$k$")
        claim = claim.replace("Clipping test values", "Clipping validation and test values")
        lines.append(f"{claim} & {f3(r.median)} & {r.assays} & {r.proteins} & {fp(r.p_protein)} & "
                     f"{fp(r.holm)} & {'yes' if r.survives else 'no'} \\\\")
    m, s = len(f), int(f.survives.sum())
    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{The {m} tests behind the main claims about block 60 under random folds, corrected together.}}
\label{{tab:multiplicity}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrrrrc}}
\toprule
Claim & Median & Assays & Proteins & $p$ & Holm $p$ & $<0.05$ \\
\midrule
""" + "\n".join(lines) + rf"""
\bottomrule
\end{{tabular}}
\vspace{{2pt}}
\begin{{minipage}}{{\linewidth}}\footnotesize
Each row is a paired difference in held-out $R^2$ (Spearman where stated), with the first-named quantity minus the second; ``Assays'' and ``Proteins'' count units on which the difference is positive. $p$ is a two-sided exact sign test over the 73 proteins after averaging within protein; Holm's step-down correction is applied over all {m} rows, and {s} are below 0.05. The global-threshold row is a null that the text interprets with an equivalence interval. The PCA row uses the projection fitted on all rows of an assay; fitted within each fold the difference is $0.058$ to $0.082$ (Table~\ref{{tab:controls}}). Random retention of 64 coordinates is a weak control, as the main text explains, and its row is kept because the family of tests was fixed before the revision of that control.
\end{{minipage}}
\end{{table}}
"""
    (paper / "appendix/multiplicity.tex").write_text(tex)


def table_ksweep(w, paper):
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]
    rep = lambda kk: "topk" if kk == 64 else ("preact" if kk == 16384 else f"topk{kk}")
    lines = []
    for kk in ks:
        a, b = w[k(rep(kk), "z")].median(), w[k(rep(kk), "floor0.25")].median()
        print("ksweep", kk, a, b)
        lines.append(f"${kk:,}$".replace(",", "{,}") + f" & {f3(a)} & {f3(b)} \\\\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Median held-out $R^2$ of Top-$k$ codes of the same pre-Top-$k$ matrix against $k$, 84 assays.}
\label{tab:ksweep}
\small
\begin{tabular}{rrr}
\toprule
$k$ & Per-feature $z$ & Floor, $q=0.25$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\begin{minipage}{0.6\linewidth}\footnotesize
$k=64$ is the released code and $k=16{,}384$ the full pre-Top-$k$ code.
\end{minipage}
\end{table}
"""
    (paper / "appendix/ksweep.tex").write_text(tex)


def main():
    """Write every table. Argument: output directory (default outputs/tables)."""
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    for d in ("main_tables", "appendix"):
        (paper / d).mkdir(parents=True, exist_ok=True)
    wr = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    ws = pd.read_csv(O / "study13_wide_rho.csv", index_col=0)
    table_stages(wr, paper)
    table_matrix(wr, paper)
    table_matrix(ws, paper, name="matrix_spearman", metric="Spearman $\\rho$",
                 label="tab:matrix_spearman")
    table_reductions(wr, paper)
    table_position(wr, ws, paper)
    table_family(paper)
    table_ksweep(wr, paper)
    table_blockval(paper)
    table_layers(paper)
    table_interplm(paper)
    table_lownsae(paper)


def table_blockval(paper):
    """Block validation and narrower grid (study10) against the main protocol (study13)."""
    b = pd.read_csv(O / "study10_wide.csv", index_col=0)
    w = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    kb = lambda r, c: f"{r}|{c}|random"
    print(f"blockval dense median R2: z {b[kb('dense', 'z')].median():.4f}, "
          f"centring {b[kb('dense', 'center')].median():.4f}")
    lines = []
    for c in ("z", "zclip", "floor0.25", "center", "sup5", "nested"):
        cells = [LAB[c]]
        for tab, key in ((b, kb), (w, k)):
            vals = [np.median(tab[key(a, c)] - tab[key(bb, c)]) for a, bb in
                    (("zscored", "preact"), ("preact", "topk"), ("dense", "topk"),
                     ("rand_proj", "preact"))]
            print("blockval", c, [round(v, 4) for v in vals])
            cells += [f3(v) for v in vals]
        lines.append(" & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Median paired differences in held-out $R^2$ under the original protocol (validation on a block of later sites, penalty grid $10^{-2}$ to $10^{5}$) and under the main protocol (random validation, grid $10^{-4}$ to $10^{9}$), 84 assays.}
\label{tab:blockval}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
& \multicolumn{4}{c}{Original protocol} & \multicolumn{4}{c}{Main protocol} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Convention & Encode & Top-$k$ & Dense $-$ Top-$k$ & Random $-$ pre-Top-$k$ & Encode & Top-$k$ & Dense $-$ Top-$k$ & Random $-$ pre-Top-$k$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (paper / "appendix/block_validation_table.tex").write_text(tex)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "blockval":
    table_blockval(Path(sys.argv[1]))


def table_sampling(paper):
    s = pd.read_csv(O / "study13_sampling.csv")
    lab = {"encode, z": "Encoding cost, $z$", "encode, nested": "Encoding cost, selected",
           "Top-k step, z": "Top-$k$ cost, $z$", "Top-k step, nested": "Top-$k$ cost, selected",
           "dense - Top-k, z": "Dense $-$ Top-$k$, $z$",
           "dense - Top-k, nested": "Dense $-$ Top-$k$, selected",
           "random - pre-Top-k, nested": "Random $-$ pre-Top-$k$, selected"}
    lines = []
    for r in s.itertuples():
        lines.append(f"{lab[r.quantity]} & {f3(r.unweighted)} & {f3(r.weighted)} & "
                     f"$[{f3(r.lo)[1:-1]},\\ {f3(r.hi)[1:-1]}]$ & {f3(r.trunc)} & {f3(r.others)} & "
                     f"{r.p_trunc:.2f} \\\\")
        print("sampling", r.quantity, r.unweighted, r.weighted, r.trunc, r.others, r.p_trunc)
    tex = r"""Two features of the design could drive the reported medians: the 84 assays are a stratified
rather than random sample, and nine constructs are longer than the 1,024-token extraction window.
Assays were selected by taking every candidate below 0.75 positional coverage and a random 40 of the 156
at or above it, so each high-coverage assay can be weighted by $156/40=3.9$ to represent the candidate
pool. Table~\ref{tab:weighted} compares the unweighted and weighted medians, with weighted
protein-bootstrap intervals, and compares the nine truncated constructs with the others (two-sided
Mann--Whitney test). Weighting moves the $z$-scored encoding cost by $0.026$ and every quantity under the
selected convention by at most $0.001$. The truncated constructs differ from the others in two
quantities under the selected convention, a larger encoding cost and a larger lead of the random
projection; truncation is confounded with construct length, and nine assays are too few to separate the
two.

\begin{table}[htbp]
\centering
\caption{Medians before and after reweighting the stratified sample to its candidate pool, and for truncated against other constructs (held-out $R^2$, main protocol).}
\label{tab:weighted}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrlrrr}
\toprule
Quantity & Unweighted & Weighted & Weighted 95\% CI & Truncated & Others & $p$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (paper / "appendix/sampling_sensitivity.tex").write_text(tex)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "sampling":
    table_sampling(Path(sys.argv[1]))


def table_layers(paper):
    d = (pd.read_csv(O / "study14_layers.csv") if (O / "study14_layers.csv").exists() else
         pd.concat([pd.read_csv(p) for p in sorted((O / "study14").glob("*.csv"))], ignore_index=True))
    w60 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    s7 = pd.read_csv(O / "study7_stages_fair.csv").set_index("assay")
    lines = []
    for L in (20, 40, 60, 70):
        if L == 60:
            b = pd.DataFrame({f"{r}|{c}": w60[k(r, c)] for r in ("dense", "zscored", "preact", "topk")
                              for c in ("z", "floor0.25", "center", "nested")})
            rare = s7.P_rare.median()
        else:
            g = d[d.layer == L]
            b = g.assign(key=g.rep + "|" + g.conv).pivot_table(index="assay", columns="key", values="r2")
            rare = g[(g.rep == "preact") & (g.conv == "z")].d_rare.median()
        for c, name in (("z", "Per-feature $z$"), ("nested", "Selected")):
            head = ([str(L), f"{rare:,.0f}", f3(b["dense|z"].median())] if c == "z" else ["", "", ""])
            cells = head + [name]
            for a, bb in (("zscored", "preact"), ("preact", "topk"), ("dense", "topk")):
                r = contrast(b, f"{a}|{c}", f"{bb}|{c}")
                print("layer", L, c, a, bb, r["med"], r["lo"], r["hi"], r["wp"], r["np_"], r["p"])
                cells.append(ci(r))
            cells.append(f"{r['wp']}/{r['np_']}")
            lines.append(" & ".join(cells) + " \\\\")
        if L != 70:
            lines.append("\\addlinespace")
    tex = r"""\begin{table}[t]
\centering
\caption{The released SAEs for four blocks of ESMC-6B, 84 assays each: median encoding cost, Top-$k$ cost, and dense-minus-Top-$k$ gap in held-out $R^2$ with 95\% protein-bootstrap intervals, under per-feature $z$-scoring and the convention selected on validation.}
\label{tab:layers}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{rrrllllr}
\toprule
Block & Rare & Dense $R^2$ & Convention & Encoding & Top-$k$ & Dense $-$ Top-$k$ & Proteins \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Each block's SAE is applied to the output of that block. ``Rare'' is the median number of latents of the pre-Top-$k$ code nonzero on fewer than 1\% of an assay's variants. ``Dense $R^2$'' is the median under $z$-scoring. Differences follow Table~\ref{tab:stages}; a negative Top-$k$ cost is an apparent gain. ``Proteins'' counts the 73 proteins on which the dense input is ahead of the Top-$k$ code. Block 60 repeats the main analysis.
\end{minipage}
\end{table}
"""
    (paper / "main_tables/layers.tex").write_text(tex)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "layers":
    table_layers(Path(sys.argv[1]))


def table_interplm(paper):
    """InterPLM L1 SAEs on ESM-2 650M: released code against dense input."""
    w = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    ws = pd.read_csv(O / "study15_wide_spearman.csv", index_col=0)
    d = (pd.read_csv(O / "study15_long.csv") if (O / "study15_long.csv").exists() else
         pd.concat([pd.read_csv(p) for p in sorted((O / "study15").glob("*.csv"))]))
    lines = []
    for L in (18, 24, 30):
        g = d[(d.layer == L) & (d.rep == "sae") & (d.conv == "z")]
        kk = lambda r, c: f"{L}|{r}|{c}"
        cells = [str(L), f"{g.d_live.median():,.0f}", f"{g.d_rare.median():,.0f}",
                 f3(w[kk("dense", "z")].median())]
        for c in ("z", "maxabs", "center", "nested"):
            cells.append(f3(w[kk("sae", c)].median()))
        rz = contrast(w, kk("dense", "z"), kk("sae", "z"))
        rn = contrast(w, kk("dense", "nested"), kk("sae", "nested"))
        cr = contrast(w, kk("sae", "zclip_rare"), kk("sae", "z"))
        rp = contrast(w, kk("rand_proj", "nested"), kk("sae", "nested"))
        sz = contrast(ws, kk("dense", "z"), kk("sae", "z"))
        sn = contrast(ws, kk("dense", "nested"), kk("sae", "nested"))
        print("interplm", L, len(w), rz["med"], rn["med"], cr["med"], sz["med"], sn["med"],
              [w[kk("sae", c)].median() for c in ("z", "maxabs", "center", "nested")])
        cells += [ci(rz), ci(rn), f3(sz["med"]), f3(sn["med"]), ci(cr), ci(rp)]
        lines.append(" & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[t]
\centering
\caption{The InterPLM L1 SAEs on three layers of ESM-2 650M, 84 assays: median held-out $R^2$ of the released code under four conventions, and the median gap between the dense input and the released code.}
\label{tab:interplm}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{rrrrrrrrllrrll}
\toprule
& & & & \multicolumn{4}{c}{Released code, median $R^2$} & \multicolumn{2}{c}{Dense $-$ code, $R^2$ [95\% CI]} & \multicolumn{2}{c}{Dense $-$ code, $\rho$} & & \\
\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
Layer & Live & Rare & Dense $R^2$ & $z$ & Max-abs & Centring & Selected & $z$ & Selected & $z$ & Selected & Clip rare $-$ $z$ & Random $-$ code \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
The released code is $\mathrm{ReLU}(\mathbf{W}_{\mathrm{enc}}(\mathbf{h}-\mathbf{b})+\mathbf{b}_{\mathrm{enc}})$ with the default weights of the release, which scale each latent to a maximum activation of 1 on Swiss-Prot; it has no hard sparsity cut. ``Live'' and ``Rare'' are median numbers of latents nonzero on at least one variant and on fewer than 1\% of variants. Differences are medians of per-assay paired differences, dense input minus released code under the same convention. ``Clip rare $-$ $z$'' is the gain from clipping the standardized values of rare latents to their training range. ``Random $-$ code'' is a rectified Gaussian random projection of $\mathbf{h}-\mathbf{b}$ to 10,240 dimensions (entries with variance $1/1280$) minus the released code, under the selected convention.
\end{minipage}
\end{table}
"""
    (paper / "main_tables/interplm.tex").write_text(tex)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "interplm":
    table_interplm(Path(sys.argv[1]))


def table_lownsae(paper):
    """Re-run of the published LowNSAE learning curve under five scalings."""
    g = pd.read_csv(O / "lownsae_summary.csv")
    piv = g.pivot_table(index=["dataset", "train_size"], columns="conv", values="diff")
    lab = {"standard": "\\texttt{StandardScaler} (published)", "clip_rare": "Clip rare test values",
           "floor25": "Floor, $q=0.25$", "selected": "Selected on validation",
           "center": "Centring only"}
    lines = []
    for c in ("standard", "clip_rare", "floor25", "selected", "center"):
        x = g[g.conv == c]
        agree = "--" if c == "standard" else f"{int((np.sign(piv[c]) == np.sign(piv['standard'])).sum())}/30"
        print("lownsae", c, int((piv[c] > 0).sum()), x["diff"].mean(),
              x[x.train_size <= 24]["diff"].mean(), x[x.train_size >= 96]["diff"].mean(), agree)
        lines.append(f"{lab[c]} & {int((piv[c] > 0).sum())}/30 & {f3(x['diff'].mean())} & "
                     f"{f3(x[x.train_size <= 24]['diff'].mean())} & "
                     f"{f3(x[x.train_size >= 96]['diff'].mean())} & {agree} \\\\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Re-run of the published low-$N$ comparison of \citet{tsui2025lowN}: SAE probe minus fine-tuned ESM-2 probe, mean test Spearman over nine runs, six assays and five training sizes (30 cells).}
\label{tab:lownsae}
\small
\begin{tabular}{lrrrrr}
\toprule
Scaling inside the probe & SAE ahead & Mean difference & Sizes $\le 24$ & Sizes $\ge 96$ & Sign as published \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\begin{minipage}{\linewidth}\footnotesize
Assays: DLG4\_HUMAN\_Faure\_2021, F7YBW8\_MESOW\_Ding\_2023, GFP\_AEQVI\_Sarkisyan\_2016, GRB2\_HUMAN\_Faure\_2021, SPG1\_STRSG\_Olson\_2014, SPG1\_STRSG\_Wu\_2016; training sizes 6, 8, 24, 96, 384; 10\% held-out test set; penalty from the published grid on a 10\% validation split. ``Sign as published'' counts cells in which the difference has the same sign as under \texttt{StandardScaler}. Rare columns are those nonzero on at most $\max(1,\lfloor 0.01\,n\rfloor)$ training rows.
\end{minipage}
\end{table}
"""
    (paper / "appendix/lownsae_table.tex").write_text(tex)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "lownsae":
    table_lownsae(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
