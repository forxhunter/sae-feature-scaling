#!/usr/bin/env python3
"""Summary of the float32 repeat (study19_fp32.py): numbers file and ESI table.

Reads outputs/study19/{assay}.csv and {assay}_diag.csv. Writes

    outputs/study19_numbers.txt          every number quoted in the text
    <paper>/SI/tables/precision.tex      ESI table (if a paper directory is given)
    <paper>/SI/tables/precision_layers.tex   the same comparison at blocks 20, 40, 70

Block 60 is read from outputs/study19; blocks 20, 40 and 70 from outputs/study19_l{L} when
those directories exist, and are appended after the block-60 numbers.

All statistics are over the assays for which the float32 forward pass was run. Medians are
taken across assays; ranges are the smallest and largest assay.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
lines: list[str] = []


def P(s=""):
    print(s)
    lines.append(s)


def f3(x):
    return f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$") if x < 0 else f"{x:.3f}"


def block(sub):
    """Print the numbers of one block; return the count of assays, table rows and extras."""
    files = sorted(p for p in (O / sub).glob("*.csv") if not p.name.endswith("_diag.csv"))
    d = pd.concat([pd.read_csv(p) for p in files])
    g = pd.concat([pd.read_csv(p) for p in sorted((O / sub).glob("*_diag.csv"))])
    n = d.assay.nunique()
    P(f"assays with a float32 forward pass: {n}")
    w = d.pivot_table(index="assay", columns=["precision", "rep", "conv"], values="r2")

    P("\n== Activations and supports (median across assays [min, max])")

    def stat(col, fmt="{:.3f}"):
        v = g[col]
        return fmt.format(v.median()), fmt.format(v.min()), fmt.format(v.max())

    for col, name, fmt in (
            ("dense_rel_diff_median", "median relative difference of dense activations", "{:.4f}"),
            ("live16", "live latents, float16", "{:.0f}"), ("live32", "live latents, float32", "{:.0f}"),
            ("rare16", "rare latents, float16", "{:.0f}"), ("rare32", "rare latents, float32", "{:.0f}"),
            ("rare16_same_support", "float16 rare latents with identical support in float32", "{:.3f}"),
            ("rare16_still_rare", "float16 rare latents still rare in float32", "{:.3f}"),
            ("rare32_also_rare16", "float32 rare latents also rare in float16", "{:.3f}"),
            ("rare_value_relerr_median", "median relative difference of rare-latent values", "{:.3f}"),
            ("median_nonzero_all", "median nonzero activation, all latents", "{:.3f}"),
            ("median_nonzero_rare", "median nonzero activation, rare latents", "{:.3f}"),
            ("rare_max_below_0p001_median", "rare latents with maximum below 1e-3 of the median nonzero activation", "{:.3f}"),
            ("rare_max_below_0p01_median", "rare latents with maximum below 1e-2 of the median nonzero activation", "{:.3f}"),
            ("rare_single_row", "rare latents nonzero on exactly one variant", "{:.3f}"),
            ("min_sd16", "smallest live SD, float16", "{:.2e}"), ("min_sd32", "smallest live SD, float32", "{:.2e}"),
            ("topk_identical_rows", "variants with identical Top-k support in both precisions", "{:.3f}"),
            ("study13_dev_max", "largest deviation of the float16 arm from study13, all conventions", "{:.1e}"),
            ("study13_dev_max_bounded", "largest deviation of the float16 arm from study13, bounded conventions", "{:.1e}")):
        m, lo, hi = stat(col, fmt)
        P(f"{name}: {m} [{lo}, {hi}]")
    ratio = g.median_nonzero_rare / g.median_nonzero_all
    P(f"ratio of rare to overall median nonzero activation: {ratio.median():.3f} "
      f"[{ratio.min():.3f}, {ratio.max():.3f}]")

    P("\n== Ridge probes, median held-out R2 across assays")
    rows = []
    for conv, cname in (("z", "$z$-score"), ("nested", "selected")):
        for prec in ("float16", "float32"):
            h, u, a = (w[(prec, r, conv)] for r in ("dense", "preact", "topk"))
            P(f"{conv:7s} {prec}: dense {h.median():.3f}  pre-Top-k {u.median():.3f}  "
              f"Top-k {a.median():.3f}  dense-preTopk {(h - u).median():+.3f}  "
              f"Top-k step {(u - a).median():+.3f}  dense-Topk {(h - a).median():+.3f}  "
              f"assays with dense > pre-Top-k {int(((h - u) > 0).sum())}/{n}  "
              f"assays with Top-k > pre-Top-k {int(((a - u) > 0).sum())}/{n}")
            rows.append((cname, prec, h.median(), u.median(), a.median(), (h - u).median(),
                         (u - a).median(), (h - a).median()))
    P("\n== Paired change, float32 minus float16, per assay")
    for conv in ("z", "nested", "center", "floor0.25"):
        for rep in ("dense", "preact", "topk"):
            dlt = w[("float32", rep, conv)] - w[("float16", rep, conv)]
            P(f"{conv:9s} {rep:6s}: median {dlt.median():+.4f}  median |change| {dlt.abs().median():.4f}  "
              f"max |change| {dlt.abs().max():.3f}")
    worst = 0.0
    for x, y in (("dense", None), ("preact", None), ("topk", None), ("dense", "preact"),
                 ("preact", "topk"), ("dense", "topk")):
        v = [(w[(p_, x, "nested")] - (w[(p_, y, "nested")] if y else 0)).median()
             for p_ in ("float16", "float32")]
        worst = max(worst, abs(v[0] - v[1]))
    P(f"selected convention: largest difference between precisions among the three medians and "
      f"the three median differences {worst:.4f}")
    worst_pair = max(abs((w[("float16", x, "nested")] - w[("float16", y, "nested")]).median()
                         - (w[("float32", x, "nested")] - w[("float32", y, "nested")]).median())
                     for x, y in (("dense", "preact"), ("preact", "topk"), ("dense", "topk")))
    P(f"selected convention: largest difference between precisions among the three median paired "
      f"differences {worst_pair:.4f}")
    for rep in ("dense", "preact", "topk"):
        dlt = (w[("float32", rep, "nested")] - w[("float16", rep, "nested")]).abs()
        P(f"selected convention, {rep}: median R2 float16 {w[('float16', rep, 'nested')].median():.3f}, "
          f"float32 {w[('float32', rep, 'nested')].median():.3f}; assays with |change| above 0.01: "
          f"{int((dlt > 0.01).sum())}/{n}, above 0.005: {int((dlt > 0.005).sum())}/{n}")
    for conv in ("z", "nested"):
        e16 = w[("float16", "dense", conv)] - w[("float16", "preact", conv)]
        e32 = w[("float32", "dense", conv)] - w[("float32", "preact", conv)]
        P(f"dense - pre-Top-k under {conv}: float16 {e16.median():+.3f}, float32 {e32.median():+.3f}, "
          f"Spearman across assays {e16.corr(e32, method='spearman'):.2f}")
    clipgain16 = w[("float16", "preact", "nested")] - w[("float16", "preact", "z")]
    clipgain32 = w[("float32", "preact", "nested")] - w[("float32", "preact", "z")]
    P(f"pre-Top-k code, selected minus z: float16 {clipgain16.median():+.3f} "
      f"({int((clipgain16 > 0).sum())}/{n} assays), float32 {clipgain32.median():+.3f} "
      f"({int((clipgain32 > 0).sum())}/{n} assays)")
    same = [int((np.sign(w[("float16", a, "z")] - w[("float16", b, "z")])
                 == np.sign(w[("float32", a, "z")] - w[("float32", b, "z")])).sum())
            for a, b in (("dense", "preact"), ("topk", "preact"))]
    extra = dict(rare16=g.rare16.median(), rare32=g.rare32.median(),
                 same_support=g.rare16_same_support.median(), dense_diff=g.dense_rel_diff_median.median(),
                 worst_selected=worst, same_direction=same,
                 max_bounded=max(float((w[("float32", r, c)] - w[("float16", r, c)]).abs().median())
                                 for r in ("dense", "preact", "topk") for c in ("nested", "center", "floor0.25")))
    return n, rows, extra


def main() -> None:
    n, rows, _ = block("study19")
    layer_rows = []
    for L in (20, 40, 70):
        if not any((O / f"study19_l{L}").glob("*_diag.csv")):
            continue
        P(f"\n######## Block {L}")
        nL, rL, x = block(f"study19_l{L}")
        P(f"block {L}: assays in which the sign of the z-scored difference is the same in both "
          f"precisions: dense - pre-Top-k {x['same_direction'][0]}/{nL}, Top-k - pre-Top-k "
          f"{x['same_direction'][1]}/{nL}; largest median |change| among bounded conventions "
          f"{x['max_bounded']:.4f}")
        layer_rows.append((L, nL, rL, x))
    (O / "study19_numbers.txt").write_text("\n".join(lines) + "\n")

    if len(sys.argv) > 1:
        body = "\n".join(
            f"{c} & {p} & {f3(h)} & {f3(u)} & {f3(a)} & {f3(hu)} & {f3(ua)} & {f3(ha)} \\\\"
            + ("\n\\addlinespace" if p == "float32" and c.startswith("$z$") else "")
            for c, p, h, u, a, hu, ua, ha in rows)
        tex = r"""\begin{table}[htbp]
\centering
\caption{Float16 and float32 forward passes of ESMC-6B on """ + str(n) + r""" assays: median held-out $R^2$ of the block-60 representations and median paired differences, under per-feature $z$-scoring and under the convention selected on validation. In the float32 rows the forward pass is in float32 and the SAE encoding in float64.}
\label{tab:precision}
\small
\begin{tabular}{llrrrrrr}
\toprule
Scaling & Forward pass & $\mathbf{h}$ & $\mathbf{u}$ & $\mathbf{a}$ & $\mathbf{h}-\mathbf{u}$ & $\mathbf{u}-\mathbf{a}$ & $\mathbf{h}-\mathbf{a}$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
        out = Path(sys.argv[1]) / "SI/tables/precision.tex"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex)
        print("wrote", out)
        if layer_rows:
            body = []
            for L, nL, rL, x in layer_rows:
                r = {(c, p): v for c, p, *v in rL}
                cells = [str(L), str(nL), f"{x['rare16']:,.0f}", f"{x['rare32']:,.0f}",
                         f"{x['same_support']:.3f}"]
                for c in ("$z$-score", "selected"):
                    for i in (3, 5):  # dense - pre-Top-k, dense - Top-k
                        cells += [f3(r[(c, "float16")][i]), f3(r[(c, "float32")][i])]
                body.append(" & ".join(cells) + " \\\\")
            tex = r"""\begin{table}[htbp]
\centering
\caption{Float16 and float32 forward passes of ESMC-6B at blocks 20, 40 and 70: rare latents of the pre-Top-$k$ code and median paired differences in held-out $R^2$ under per-feature $z$-scoring and under the convention selected on validation.}
\label{tab:precision_layers}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{rrrrrrrrrrrrr}
\toprule
& & \multicolumn{2}{c}{Rare latents} & & \multicolumn{4}{c}{$z$-score} & \multicolumn{4}{c}{Selected} \\
\cmidrule(lr){3-4}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
& & & & Same & \multicolumn{2}{c}{$\mathbf{h}-\mathbf{u}$} & \multicolumn{2}{c}{$\mathbf{h}-\mathbf{a}$} & \multicolumn{2}{c}{$\mathbf{h}-\mathbf{u}$} & \multicolumn{2}{c}{$\mathbf{h}-\mathbf{a}$} \\
Block & Assays & fp16 & fp32 & support & fp16 & fp32 & fp16 & fp32 & fp16 & fp32 & fp16 & fp32 \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
            out = Path(sys.argv[1]) / "SI/tables/precision_layers.tex"
            out.write_text(tex)
            print("wrote", out)


if __name__ == "__main__":
    main()
