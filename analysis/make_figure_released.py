#!/usr/bin/env python3
"""Figure of the ten released SAE codes (main text) and its numbers.

(A) Median gap in held-out R^2 between the dense input and the released code, 84 assays,
random folds, under per-feature z-scoring and under the convention selected on validation,
with 95% protein-bootstrap intervals.
(B) Median change in held-out R^2 of a z-scored code when its standardized validation and
test values are clipped to the range of the fitting variants: random folds (filled) and
position-held-out folds (open). Rows: the ten released codes and the three InterPLM codes
cut to their 64 largest latents (random folds only). The x axis is linear between -0.001
and 0.001 and logarithmic outside.

Values are recomputed from the wide tables written by the analysis scripts and printed.

Output: <fig-dir>/figure_released_v20.pdf and outputs/figure_released_numbers.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from make_figures import BLUE, GRID, INK, INK2, ORANGE, style
from make_tables_round3 import layer_frames
from summarize_study13 import contrast

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
MARGIN = 0.0198
# Group names as they are set beside the y axis (the numbers file keeps the full names).
HEAD = {"InterPLM $L_1$ codes (ESM-2 650M)": "InterPLM $L_1$ (ESM-2 650M)",
        "ESMC-6B Top-$k$ codes": "ESMC-6B Top-$k$",
        "InterProt Top-$k$ codes (ESM-2 650M)": "InterProt Top-$k$ (ESM-2 650M)"}
S = "position_strict"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", type=Path, default=O)
    args = ap.parse_args()
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    w15 = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    w21 = pd.read_csv(O / "round3_study21_wide_r2.csv", index_col=0)
    w24 = pd.read_csv(O / "round3_study24_wide_r2.csv", index_col=0)
    wl, _ = layer_frames()
    f25 = O / "round4_study25_wide_r2.csv"
    w25 = pd.read_csv(f25, index_col=0) if f25.exists() else None

    rows = []      # label, group, gap z, gap selected, clip random, clip position
    for L in (18, 24, 30):
        rows.append((f"layer {L}", "InterPLM $L_1$ codes (ESM-2 650M)",
                     contrast(w15, f"{L}|dense|z", f"{L}|sae|z"),
                     contrast(w15, f"{L}|dense|nested", f"{L}|sae|nested"),
                     contrast(w15, f"{L}|sae|zclip", f"{L}|sae|z"),
                     contrast(w21, f"{L}|sae|zclip|{S}|0", f"{L}|sae|z|{S}|0")))
    for L in (18, 24, 30):
        rows.append((f"layer {L}, cut to 64", "InterPLM $L_1$ codes (ESM-2 650M)",
                     contrast(w15, f"{L}|dense|z", f"{L}|sae_topk|z"),
                     contrast(w15, f"{L}|dense|nested", f"{L}|sae_topk|nested"),
                     contrast(w15, f"{L}|sae_topk|zclip", f"{L}|sae_topk|z"), None))
    for L in (20, 40, 60, 70):
        if L == 60:
            k = lambda r, c: f"{r}|{c}|random|11"
            src = w13
        else:
            k = lambda r, c, L=L: f"{L}|{r}|{c}|random"
            src = wl
        pos = (contrast(w25, f"esmc|{L}|topk|zclip", f"esmc|{L}|topk|z")
               if w25 is not None else None)
        rows.append((f"block {L}", "ESMC-6B Top-$k$ codes",
                     contrast(src, k("dense", "z"), k("topk", "z")),
                     contrast(src, k("dense", "nested"), k("topk", "nested")),
                     contrast(src, k("topk", "zclip"), k("topk", "z")), pos))
    for L in (16, 24, 32):
        pos = (contrast(w25, f"interprot|{L}|topk|zclip", f"interprot|{L}|topk|z")
               if w25 is not None else None)
        rows.append((f"layer {L}", "InterProt Top-$k$ codes (ESM-2 650M)",
                     contrast(w24, f"{L}|dense|z|random", f"{L}|topk|z|random"),
                     contrast(w24, f"{L}|dense|nested|random", f"{L}|topk|nested|random"),
                     contrast(w24, f"{L}|topk|zclip|random", f"{L}|topk|z|random"), pos))

    out = []
    for lab, grp, gz, gs, cr, cp in rows:
        f = lambda r: "n/a" if r is None else f"{r['med']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
        out.append(f"{grp} | {lab}: gap z {f(gz)}; gap selected {f(gs)}; clipped - z random "
                   f"{f(cr)}; clipped - z positions held out {f(cp)}")
    print("\n".join(out))
    (O / "figure_released_numbers.txt").write_text("\n".join(out) + "\n")

    # layout: rows top to bottom, a gap between groups
    y, ys, ticks, heads = 0.0, [], [], []
    prev = None
    for lab, grp, *_ in rows:
        if grp != prev:
            y -= 0.9 if prev is not None else 0.0
            heads.append((y + 0.75, grp))
            prev = grp
        ys.append(y)
        ticks.append(lab)
        y -= 1.0

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.9), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.0, 1.0]))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.86, bottom=0.17, wspace=0.07)

    ax = axes[0]
    style(ax)
    ax.grid(axis="y", visible=False)
    for yy, (lab, grp, gz, gs, cr, cp) in zip(ys, rows):
        cut = "cut" in lab
        ax.plot([gs["med"], gz["med"]], [yy, yy], color="#c9c9c9", lw=1.3, zorder=1)
        for r, col in ((gz, ORANGE), (gs, BLUE)):
            ax.plot([r["lo"], r["hi"]], [yy, yy], color=col, lw=0.8, zorder=2, alpha=0.8)
            ax.scatter([r["med"]], [yy], s=17, zorder=3, linewidths=0.9,
                       facecolors="white" if cut else col, edgecolors=col)
    ax.axvline(0, color=INK2, lw=0.6, zorder=0)
    ax.set_xlim(-0.03, 0.82)
    ax.set_xlabel("dense input $-$ code, median held-out $R^2$", fontsize=7.5, color=INK2)
    # the group names are tick labels of their own, set in italics above each group
    ax.set_yticks(ys + [yy for yy, _ in heads])
    ax.set_yticklabels(ticks + [HEAD[grp] for _, grp in heads], fontsize=7, color=INK)
    for lab in ax.get_yticklabels()[len(ys):]:
        lab.set_style("italic")
    ax.tick_params(axis="y", length=0)
    fig.text(0.012, 0.908, "A", fontsize=9, color=INK, fontweight="bold")
    ax.scatter([], [], s=17, color=ORANGE, label="per-feature $z$-scoring")
    ax.scatter([], [], s=17, color=BLUE, label="selected on validation")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.5,
              frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)

    ax = axes[1]
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xscale("symlog", linthresh=1e-3, linscale=0.35)
    for yy, (lab, grp, gz, gs, cr, cp) in zip(ys, rows):
        ax.plot([cr["lo"], cr["hi"]], [yy + 0.13, yy + 0.13], color=INK2, lw=0.8, zorder=2)
        ax.scatter([cr["med"]], [yy + 0.13], s=17, color=INK2, zorder=3, linewidths=0)
        if cp is not None:
            ax.plot([cp["lo"], cp["hi"]], [yy - 0.17, yy - 0.17], color=INK2, lw=0.8, zorder=2)
            ax.scatter([cp["med"]], [yy - 0.17], s=17, facecolors="white", edgecolors=INK2,
                       zorder=3, linewidths=0.9)
    ax.axvline(MARGIN, color=GRID, lw=0.0)
    ax.axvline(MARGIN, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=0)
    ax.set_xlim(-0.0015, 1.0)
    ax.set_xticks([0, 0.001, 0.01, 0.1, 1.0])
    ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("change in $R^2$ of the $z$-scored code when held-out\nvalues are clipped "
                  "to the fitting range", fontsize=7.5, color=INK2)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.02, 1.07, "B", transform=ax.transAxes, fontsize=9, color=INK, fontweight="bold")
    ax.scatter([], [], s=17, color=INK2, label="random folds")
    ax.scatter([], [], s=17, facecolors="white", edgecolors=INK2, linewidths=0.9,
               label="positions held out")
    first = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.5,
                      frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
    ax.add_artist(first)
    line = plt.Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 2)),
                      label=f"margin, {MARGIN}")
    ax.legend(handles=[line], loc="lower right", fontsize=6.5, frameon=False, handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.2)
    ax.set_ylim(min(ys) - 1.75, max(ys) + 1.3)

    fig.savefig(args.fig_dir / "figure_released_v20.pdf")
    fig.savefig(args.fig_dir / "figure_released_v20.png", dpi=200)
    print("wrote", args.fig_dir / "figure_released_v20.pdf")


if __name__ == "__main__":
    main()
