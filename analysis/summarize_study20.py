#!/usr/bin/env python3
"""Summary of the lasso and MLP read-outs (study20_readouts.py).

For each model, and for every assay it has finished: medians of held-out R^2 and Spearman
for the dense input, the pre-Top-k code and the Top-k code under each scaling convention,
and paired differences with protein-bootstrap intervals and protein-level sign tests, using
the same helper as the ridge analysis.

Writes outputs/study20_numbers.txt and, if a paper directory is given,
<paper>/SI/tables/readouts.tex.

Runs added in revision are appended after those numbers when their directories exist: the
tuned MLP on two grids (outputs/study20/mlp_tuned, mlp_wide), and lasso and MLP on the InterPLM L1 codes
(outputs/study20/{model}_interplm_l{L}, mlp_tuned_interplm_l24, mlp_wide_interplm_l24). They go to
<paper>/SI/tables/readouts_tuned.tex and <paper>/SI/tables/readouts_l1.tex.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_study13 import contrast

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
NAME = {"lasso": "Lasso", "mlp": "MLP", "z": "$z$-score", "center": "centring",
        "floor0.25": "floor, $q=0.25$", "zclip": "$z$-score, clipped"}
lines: list[str] = []


def P(s=""):
    print(s)
    lines.append(s)


def ci(r, nd=3):
    f = lambda x: f"{x:+.{nd}f}".replace("+", "$+$").replace("-", "$-$")
    return f"{f(r['med'])} [{f(r['lo'])}, {f(r['hi'])}]"


def m3(x):
    return f"{x:.3f}".replace("-", "$-$")


def picks_line(d, tag):
    """Share of folds in which each width and weight decay of the tuned grid was selected."""
    for rep in dict.fromkeys(d.rep):
        wd, wi = Counter(), Counter()
        for s in d[d.rep == rep].picks:
            for x in s.split(";"):
                a, b, _ = x.split("|")
                wi[int(a)] += 1
                wd[float(b)] += 1
        tot = sum(wi.values())
        P(f"{tag} {rep}: selected width " + " ".join(f"{k}: {v / tot:.2f}" for k, v in sorted(wi.items()))
          + "; weight decay " + " ".join(f"{k:g}: {v / tot:.2f}" for k, v in sorted(wd.items())))


GRIDS = (("mlp_tuned", "tuned mlp", r"$3\times3$"), ("mlp_wide", "wide-grid mlp", r"$4\times5$"))
# The two grids of study20_readouts.py (--mlp-grid tuned, wide): widths, weight decays.
AXES = {"mlp_tuned": ((64, 256, 1024), (1e-4, 1e-2, 1.0)),
        "mlp_wide": ((16, 64, 256, 1024), (1e-4, 1e-2, 1.0, 10.0, 100.0))}


def edge_line(d, tag, widths, wds):
    """Share of selections at the smallest and largest value of each axis of the grid."""
    for rep in dict.fromkeys(d.rep):
        wd, wi = Counter(), Counter()
        for s in d[d.rep == rep].picks:
            for x in s.split(";"):
                a, b, _ = x.split("|")
                wi[int(a)] += 1
                wd[float(b)] += 1
        assert set(wi) <= set(widths) and set(wd) <= set(wds), (set(wi), set(wd))
        tot = sum(wi.values())
        P(f"{tag} {rep}: selections at the ends of the grid: smallest width {wi[min(widths)] / tot:.2f}, "
          f"largest width {wi[max(widths)] / tot:.2f}, smallest weight decay {wd[min(wds)] / tot:.2f}, "
          f"largest weight decay {wd[max(wds)] / tot:.2f}")


N_ALPHAS = 20   # points of the lasso path in study20_readouts.py


def lasso_line(d, tag, n_alphas=N_ALPHAS):
    """Convergence record of the lasso path: per representation and convention, the share of
    folds whose selected point stopped before the iteration limit, and the share of
    selections at the two ends of the path (index 0 is the largest penalty)."""
    for (rep, conv), g in d.groupby(["rep", "conv"], sort=False):
        ok = tot = first = last = 0
        for s in g.lasso_sel:
            for x in s.split(";"):
                i, c, _ = (int(v) for v in x.split("|"))
                assert 0 <= i < n_alphas and c in (0, 1), x
                tot += 1
                ok += c
                first += i == 0
                last += i == n_alphas - 1
        P(f"{tag} {rep}|{conv}: folds {tot}, selected point converged {ok / tot:.3f}, "
          f"selected at the largest penalty {first / tot:.3f}, at the smallest penalty {last / tot:.3f}")


def lasso_repeat(base, other, tag):
    """A repeat of a lasso run (same settings with the convergence record, or a larger
    iteration limit) against the first run: largest absolute change in R2 over assays, and
    the medians of both runs."""
    a = pd.concat([pd.read_csv(q) for q in sorted(base.glob("*.csv"))])
    b = pd.concat([pd.read_csv(q) for q in sorted(other.glob("*.csv"))])
    m = a.merge(b, on=["assay", "rep", "conv"], suffixes=("_a", "_b"))
    P(f"{tag}: {m.assay.nunique()} assays in both runs")
    for (rep, conv), g in m.groupby(["rep", "conv"], sort=False):
        dlt = (g.r2_b - g.r2_a).abs()
        # z-scored codes reach R2 of -10 to -10,000 in some assays; there the change is
        # also given relative to the size of the value.
        rel = dlt / g.r2_a.abs().clip(lower=1.0)
        paired = (g.r2_b - g.r2_a).median()
        P(f"{tag} {rep}|{conv}: median R2 {g.r2_a.median():.4f} -> {g.r2_b.median():.4f}, "
          f"median paired change {paired:+.4f}, "
          f"largest |change| {dlt.max():.2e}, assays with |change| > 0.005: {(dlt > 0.005).sum()}, "
          f"> 0.001: {(dlt > 0.001).sum()}, > 1e-6: {(dlt > 1e-6).sum()}; "
          f"largest |change| relative to max(1, |R2|) {rel.max():.2e}")
        big = g[dlt > 0.001]
        if 0 < len(big) <= 3:       # few enough to name
            for r in big.itertuples():
                P(f"    {r.assay}: R2 {r.r2_a:.2f} -> {r.r2_b:.2f} (|change| {abs(r.r2_b - r.r2_a):.3f}), "
                  f"Spearman {r.spearman_a:.4f} -> {r.spearman_b:.4f}")
    return b


def lasso_same_index(a, b, tag):
    """Selected path index per fold in two runs with different paths: number of folds with
    the same index and the largest index selected in the second run."""
    m = a.merge(b, on=["assay", "rep", "conv"], suffixes=("_a", "_b"))
    for (rep, conv), g in m.groupby(["rep", "conv"], sort=False):
        same = tot = top = 0
        for x, y in zip(g.lasso_sel_a, g.lasso_sel_b):
            for u, v in zip(x.split(";"), y.split(";")):
                i, j = int(u.split("|")[0]), int(v.split("|")[0])
                tot += 1
                same += i == j
                top = max(top, j)
        P(f"{tag} {rep}|{conv}: same selected index in {same} of {tot} folds, "
          f"largest selected index in the longer path {top} (indices 0 to 25)")


def lasso_gaps(base, other, tag, pairs):
    """Paired differences between representations in a first lasso run and in a sensitivity
    run, on the assays that both runs contain: median paired difference with its
    protein-bootstrap interval in each run, and the median over assays of the change of
    the difference."""
    a = pd.concat([pd.read_csv(q) for q in sorted(base.glob("*.csv"))])
    b = pd.concat([pd.read_csv(q) for q in sorted(other.glob("*.csv"))])
    common = sorted(set(a.assay) & set(b.assay))
    wide = []
    for d in (a, b):
        w = d[d.assay.isin(common)].pivot_table(index="assay", columns=["rep", "conv"], values="r2")
        w.columns = [f"{r}|{c}" for r, c in w.columns]
        wide.append(w)
    for conv in dict.fromkeys(a.conv):
        for x, y in pairs:
            ra, rb = (contrast(w, f"{x}|{conv}", f"{y}|{conv}") for w in wide)
            ch = ((wide[1][f"{x}|{conv}"] - wide[1][f"{y}|{conv}"])
                  - (wide[0][f"{x}|{conv}"] - wide[0][f"{y}|{conv}"]))
            P(f"{tag} {conv} {x} - {y}, {len(common)} assays: first run {ra['med']:+.4f} "
              f"[{ra['lo']:+.4f}, {ra['hi']:+.4f}], this run {rb['med']:+.4f} "
              f"[{rb['lo']:+.4f}, {rb['hi']:+.4f}], median change of the difference "
              f"{ch.median():+.4f}, range {ch.min():+.4f} to {ch.max():+.4f}, "
              f"largest |change| rounded up {np.ceil(ch.abs().max() * 1e4) / 1e4:.4f}")


def added_runs(paper):
    """Tuned MLP (two grids) and the read-outs of the L1 codes; printed after the original numbers."""
    tuned, l1 = [], []
    d0 = pd.concat([pd.read_csv(q) for q in sorted((O / "study20" / "mlp").glob("*.csv"))])
    for sub_name, tag, grid in GRIDS:
        sub = O / "study20" / sub_name
        if not any(sub.glob("*.csv")):
            continue
        d = pd.concat([pd.read_csv(q) for q in sorted(sub.glob("*.csv"))])
        P(f"\n== {tag}, block 60: {d.assay.nunique()} assays")
        picks_line(d, f"{tag} block 60")
        edge_line(d, f"{tag} block 60", *AXES[sub_name])
        for metric in ("r2", "spearman"):
            w = d.pivot_table(index="assay", columns=["rep", "conv"], values=metric)
            w.columns = [f"{r}|{c}" for r, c in w.columns]
            w0 = d0.pivot_table(index="assay", columns=["rep", "conv"], values=metric)
            w0.columns = [f"{r}|{c}|untuned" for r, c in w0.columns]
            w = w.join(w0)
            for conv in dict.fromkeys(d.conv):
                h, u, a = (f"{r}|{conv}" for r in ("dense", "preact", "topk"))
                hu, ua, ha = contrast(w, h, u), contrast(w, u, a), contrast(w, h, a)
                P(f"{metric:8s} {conv:9s} medians: dense {w[h].median():.3f}  pre-Top-k "
                  f"{w[u].median():.3f}  Top-k {w[a].median():.3f}")
                for nm, r in (("dense - pre-Top-k", hu), ("pre-Top-k - Top-k", ua),
                              ("dense - Top-k", ha)):
                    P(f"    {nm:18s} {r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                      f"proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
                for rep in ("dense", "preact", "topk"):
                    r = contrast(w, f"{rep}|{conv}", f"{rep}|{conv}|untuned")
                    P(f"    tuned - untuned, {rep:6s} {r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                      f"proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
                if metric == "r2":
                    tuned.append(f"{grid} & {NAME[conv]} & {m3(w[h].median())} & {m3(w[u].median())} & "
                                 f"{m3(w[a].median())} & {ci(hu)} & {ci(ua)} & {ci(ha)} \\\\")
        tuned.append("\\addlinespace")
    while tuned and tuned[-1] == "\\addlinespace":
        tuned.pop()
    for model, sub_name, label in (("lasso", "lasso", "Lasso"), ("mlp", "mlp", "MLP"),
                                   ("mlp", "mlp_tuned", r"MLP, $3\times3$ grid"),
                                   ("mlp", "mlp_wide", r"MLP, $4\times5$ grid")):
        for L in (18, 24, 30):
            sub = O / "study20" / f"{sub_name}_interplm_l{L}"
            if not any(sub.glob("*.csv")):
                continue
            d = pd.concat([pd.read_csv(q) for q in sorted(sub.glob("*.csv"))])
            plain = label.replace("$", "").replace(r"\times", " x ")
            P(f"\n== {plain}, InterPLM L1 code, ESM-2 layer {L}: {d.assay.nunique()} assays")
            if "picks" in d:
                picks_line(d, f"{plain} layer {L}")
                edge_line(d, f"{plain} layer {L}", *AXES[sub_name])
            if "lasso_sel" in d:
                lasso_line(d, f"{plain} layer {L}")
            for suffix, what in (("_conv", "repeat with the convergence record"),
                                 ("_iter20k", "iteration limit 20,000")):
                rep_dir = O / "study20" / f"{sub_name}_interplm_l{L}{suffix}"
                if model == "lasso" and any(rep_dir.glob("*.csv")):
                    b = lasso_repeat(sub, rep_dir, f"{plain} layer {L}, {what}")
                    lasso_line(b, f"{plain} layer {L}, {what}")
                    if suffix == "_iter20k":
                        lasso_gaps(sub, rep_dir, f"{plain} layer {L}, {what}", (("dense", "sae"),))
            for metric in ("r2", "spearman"):
                w = d.pivot_table(index="assay", columns=["rep", "conv"], values=metric)
                w.columns = [f"{r}|{c}" for r, c in w.columns]
                for conv in dict.fromkeys(d.conv):
                    h, a = f"dense|{conv}", f"sae|{conv}"
                    r = contrast(w, h, a)
                    P(f"{metric:8s} {conv:9s} medians: dense {w[h].median():.3f}  L1 code "
                      f"{w[a].median():.3f}  dense - L1 code {r['med']:+.3f} [{r['lo']:+.3f}, "
                      f"{r['hi']:+.3f}] proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
                    if metric == "r2":
                        l1.append(f"{label} & {L} & {NAME[conv]} & {m3(w[h].median())} & "
                                  f"{m3(w[a].median())} & {ci(r)} \\\\")
            l1.append("\\addlinespace")
    while l1 and l1[-1] == "\\addlinespace":
        l1.pop()
    rep_dir = O / "study20" / "lasso_conv"
    if any(rep_dir.glob("*.csv")):
        P("\n== Lasso, block 60, repeat with the convergence record")
        b = lasso_repeat(O / "study20" / "lasso", rep_dir, "Lasso block 60, repeat")
        lasso_line(b, "Lasso block 60, repeat")
    b60 = (("dense", "preact"), ("preact", "topk"), ("dense", "topk"))
    for suffix, label, n in (("_iter20k", "iteration limit 20,000", N_ALPHAS),
                             ("_iter20k_wide", "iteration limit 20,000, 26 penalties to 1e-4", 26)):
        sens = O / "study20" / f"lasso{suffix}"
        if any(sens.glob("*.csv")):
            tag = f"Lasso block 60, {label}"
            P(f"\n== {tag}")
            b = lasso_repeat(O / "study20" / "lasso", sens, tag)
            lasso_line(b, tag, n)
            lasso_gaps(O / "study20" / "lasso", sens, tag, b60)
            if suffix == "_iter20k":
                same_path = b
            else:
                lasso_same_index(same_path, b, "Lasso block 60, 20 against 26 penalties")
    return tuned, l1


def main() -> None:
    body = []
    for model in ("lasso", "mlp"):
        files = sorted((O / "study20" / model).glob("*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(p) for p in files])
        P(f"\n== {model}: {d.assay.nunique()} assays")
        for metric in ("r2", "spearman"):
            w = d.pivot_table(index="assay", columns=["rep", "conv"], values=metric)
            w.columns = [f"{r}|{c}" for r, c in w.columns]
            for conv in dict.fromkeys(d.conv):
                h, u, a = (f"{r}|{conv}" for r in ("dense", "preact", "topk"))
                hu, ua, ha = contrast(w, h, u), contrast(w, u, a), contrast(w, h, a)
                P(f"{metric:8s} {conv:9s} medians: dense {w[h].median():.3f}  pre-Top-k "
                  f"{w[u].median():.3f}  Top-k {w[a].median():.3f}")
                for nm, r in (("dense - pre-Top-k", hu), ("pre-Top-k - Top-k", ua),
                              ("dense - Top-k", ha)):
                    P(f"    {nm:18s} {r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                      f"proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
                if metric == "r2":
                    m3 = lambda x: f"{x:.3f}".replace("-", "$-$")
                    body.append(f"{NAME[model]} & {NAME[conv]} & {m3(w[h].median())} & "
                                f"{m3(w[u].median())} & {m3(w[a].median())} & {ci(hu)} & "
                                f"{ci(ua)} & {ci(ha)} \\\\")
            if metric == "r2":
                body.append("\\addlinespace")
        n_assays = d.assay.nunique()
        P(f"{model}: assays in the table {n_assays}")
    tuned, l1 = added_runs(None)
    (O / "study20_numbers.txt").write_text("\n".join(lines) + "\n")
    if len(sys.argv) > 1:
        while body and body[-1] == "\\addlinespace":
            body.pop()
        tex = r"""\begin{table}[htbp]
\centering
\caption{Lasso and a one-hidden-layer MLP as read-outs of the block-60 representations, 84 assays: median held-out $R^2$ and median paired differences with 95\% protein-bootstrap intervals. Positive differences are costs of the step.}
\label{tab:readouts}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrlll}
\toprule
Read-out & Scaling & $\mathbf{h}$ & $\mathbf{u}$ & $\mathbf{a}$ & $\mathbf{h}-\mathbf{u}$ & $\mathbf{u}-\mathbf{a}$ & $\mathbf{h}-\mathbf{a}$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
        out = Path(sys.argv[1]) / "SI/tables/readouts.tex"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex)
        print("wrote", out)
        if tuned:
            tex = r"""\begin{table}[htbp]
\centering
\caption{The MLP read-out of the block-60 representations with hidden width and weight decay selected on validation for each representation, convention and fold, 84 assays: median held-out $R^2$ and median paired differences with 95\% protein-bootstrap intervals. The $3\times3$ grid has widths 64, 256, and 1,024 and weight decays $10^{-4}$, $10^{-2}$, and 1; the $4\times5$ grid adds width 16 and weight decays 10 and 100.}
\label{tab:readouts_tuned}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrlll}
\toprule
Grid & Scaling & $\mathbf{h}$ & $\mathbf{u}$ & $\mathbf{a}$ & $\mathbf{h}-\mathbf{u}$ & $\mathbf{u}-\mathbf{a}$ & $\mathbf{h}-\mathbf{a}$ \\
\midrule
""" + "\n".join(tuned) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
            out = Path(sys.argv[1]) / "SI/tables/readouts_tuned.tex"
            out.write_text(tex)
            print("wrote", out)
        if l1:
            tex = r"""\begin{table}[htbp]
\centering
\caption{Lasso and MLP read-outs of the InterPLM $L_1$ codes and of the dense ESM-2 input, 84 assays: median held-out $R^2$ and the median paired difference with its 95\% protein-bootstrap interval.}
\label{tab:readouts_l1}
\small
\begin{tabular}{lrlrrl}
\toprule
Read-out & Layer & Scaling & Dense & $L_1$ code & Dense $-$ code \\
\midrule
""" + "\n".join(l1) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
            out = Path(sys.argv[1]) / "SI/tables/readouts_l1.tex"
            out.write_text(tex)
            print("wrote", out)


if __name__ == "__main__":
    main()
