#!/usr/bin/env python3
"""Figure 1 of the revised manuscript: study design.

(A) the representations that are probed, for the two SAE families, drawn as vectors whose
    cells are shaded by magnitude (the shading is schematic, not data);
(B) the probe protocol, the column scaling and the groups of scaling conventions;
(C) why a latent seen on one fitting variant takes extreme standardized values. Panel C is
    an illustration computed from the formula in the Methods with the fold size and the
    test-to-training ratio stated in the caption; it is not a plot of measured data.

Output: <fig-dir>/figure_design_v19.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from make_figures import BLUE, GREEN, GRID, INK, INK2, MUTED, ORANGE, style

HERE = Path(__file__).resolve().parent
FIG_W, FIG_H = 6.9, 4.5
CELL, STRIP_H = 0.6, 2.6          # panel units of 0.1 inch


def tint(color: str, v: float) -> tuple:
    """Blend a colour with white; v = 0 gives white, v = 1 the colour itself."""
    c = np.array(to_rgb(color))
    return tuple(1 - v * (1 - c))


def inch_axes(fig, x0: float, y0: float, w: float, h: float):
    """Axes in figure fractions whose data units are 0.1 inch in both directions."""
    ax = fig.add_axes([x0, y0, w, h])
    ax.set_xlim(0, w * FIG_W * 10)
    ax.set_ylim(0, h * FIG_H * 10)
    ax.axis("off")
    return ax


def panel_title(ax, x, y, letter, text):
    ax.text(x, y, letter, fontsize=9, fontweight="bold", color=INK, ha="left", va="baseline")
    ax.text(x + 1.6, y, text, fontsize=8, color=INK, ha="left", va="baseline")


def arrow(ax, x0, y0, x1, y1, label=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 lw=0.7, color=INK2, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, y0 + 0.45, label, ha="center", va="bottom", fontsize=5.8,
                color=INK2)


def strip(ax, x0, y, values, color, symbol, lines, note=None):
    """A vector drawn as a row of cells shaded by magnitude, labelled above and below."""
    n = len(values)
    for i, v in enumerate(values):
        ax.add_patch(Rectangle((x0 + i * CELL, y - STRIP_H / 2), CELL, STRIP_H,
                               fc=tint(color, v), ec="white", lw=0.35))
    ax.add_patch(Rectangle((x0, y - STRIP_H / 2), n * CELL, STRIP_H, fc="none", ec=INK2,
                           lw=0.6))
    xc = x0 + n * CELL / 2
    ax.text(xc, y + STRIP_H / 2 + 0.5, symbol, ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(xc, y - STRIP_H / 2 - 0.45, lines, ha="center", va="top", fontsize=6, color=INK,
            linespacing=1.2)
    if note:
        ax.text(xc, y - STRIP_H / 2 - 2.35, note, ha="center", va="top", fontsize=5.8,
                color=INK2, style="italic", linespacing=1.15)
    return x0 + n * CELL


def model(ax, x0, y, name, layers):
    """A transformer drawn as a block of stacked layers."""
    w, h, n = 6.4, 3.4, 16
    ax.add_patch(Rectangle((x0, y - h / 2), w, h, fc="#f4f4f2", ec=INK2, lw=0.7))
    for i in range(1, n):
        x = x0 + i * w / n
        ax.plot([x, x], [y - h / 2 + 0.35, y + h / 2 - 0.35], color=MUTED, lw=0.45)
    ax.text(x0 + w / 2, y + h / 2 + 0.45, name, ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(x0 + w / 2, y - h / 2 - 0.45, layers, ha="center", va="top", fontsize=6, color=INK2)
    return x0 + w


def panel_a(fig) -> None:
    ax = inch_axes(fig, 0.0, 0.535, 1.0, 0.445)
    panel_title(ax, 0.2, 18.6, "A", "Representations probed at the mutated residue")
    rng = np.random.default_rng(3)
    y1, y2 = 13.4, 5.3

    # one variant sequence feeds both models
    ys = (y1 + y2) / 2
    seq = "PEALKRG"
    for i, aa in enumerate(seq):
        hit = i == 3
        ax.add_patch(Rectangle((0.3 + i * 1.25, ys - 0.62), 1.25, 1.24,
                               fc="#d9d9d6" if hit else "white", ec=INK if hit else INK2,
                               lw=1.0 if hit else 0.5, zorder=3 if hit else 2))
        ax.text(0.3 + i * 1.25 + 0.625, ys, aa, ha="center", va="center", fontsize=5.8,
                color=INK, fontweight="bold" if hit else "normal", zorder=4)
    ax.text(0.3 + 3.5 * 1.25, ys + 1.15, "variant", ha="center", va="bottom", fontsize=6,
            color=INK2)
    ax.text(0.3 + 3.5 * 1.25, ys - 1.15, "mutated residue", ha="center", va="top", fontsize=5.8,
            color=INK2, style="italic")
    xs = 0.3 + 7 * 1.25
    ax.plot([xs, 10.4], [ys, ys], color=INK2, lw=0.7)
    ax.plot([10.4, 10.4], [y2, y1], color=INK2, lw=0.7)
    for y in (y1, y2):
        arrow(ax, 10.4, y, 11.7, y)

    # ESMC-6B with the Top-k SAE
    x = model(ax, 11.8, y1, "ESMC-6B", "blocks 20, 40, 60, 70")
    arrow(ax, x + 0.2, y1, x + 2.3, y1)
    dense = rng.uniform(0.25, 1.0, 8)
    x = strip(ax, 20.7, y1, dense, GREEN, r"$\mathbf{h}$", "dense input\n2,560")
    arrow(ax, x + 0.4, y1, x + 4.6, y1, "per token")
    std = np.clip(dense[::-1] * rng.uniform(0.6, 1.2, 8), 0.2, 1.0)
    x = strip(ax, x + 5.0, y1, std, GREEN, r"$\mathbf{t}$", "standardized\n2,560")
    arrow(ax, x + 0.4, y1, x + 4.6, y1, "encode")
    pre = np.where(rng.uniform(size=18) < 0.65, rng.uniform(0.12, 0.55, 18), 0.0)
    keep = np.argsort(pre)[-3:]
    pre[keep] = [0.75, 0.9, 1.0]
    x_u = x + 5.0
    x = strip(ax, x_u, y1, pre, ORANGE, r"$\mathbf{u}$", "pre-Top-$k$ code\n16,384",
              "many rare latents")
    arrow(ax, x + 0.4, y1, x + 4.6, y1, "Top-$k$")
    top = np.zeros(18)
    top[keep] = pre[keep]
    strip(ax, x + 5.0, y1, top, BLUE, r"$\mathbf{a}$", "released Top-$k$ code\n64 nonzero",
          "fewer rare latents,\nstrongly active")

    # ESM-2 650M with the L1 SAE: no sparsity cut after encoding
    x = model(ax, 11.8, y2, "ESM-2 650M", "layers 18, 24, 30")
    arrow(ax, x + 0.2, y2, x + 2.3, y2)
    x = strip(ax, 20.7, y2, rng.uniform(0.25, 1.0, 4), GREEN, r"$\mathbf{h}$", "dense input\n1,280")
    arrow(ax, x + 0.4, y2, x_u - 0.4, y2, "encode")
    l1 = np.where(rng.uniform(size=12) < 0.4, rng.uniform(0.1, 0.7, 12), 0.0)
    strip(ax, x_u, y2, l1, ORANGE, r"$\mathbf{f}$", "released $L_1$ code\n10,240, no sparsity cut",
          "many rare latents")


def panel_b(fig) -> None:
    ax = inch_axes(fig, 0.0, 0.015, 0.575, 0.47)
    panel_title(ax, 0.2, 19.9, "B", "Ridge probe and scaling conventions")

    # protocol
    steps = ("84 assays\n73 proteins", "5 random folds\n15% validation",
             "held-out $R^2$\nand Spearman")
    xs = (0.3, 13.6, 27.6)
    for x, s in zip(xs, steps):
        ax.text(x, 17.3, s, ha="left", va="center", fontsize=6.5, color=INK, linespacing=1.25)
    arrow(ax, 7.6, 17.3, 12.6, 17.3)
    arrow(ax, 22.3, 17.3, 26.6, 17.3)

    # a fitting matrix in which column j is a rare latent
    rng = np.random.default_rng(7)
    rows, cols, c, x0, y0, j = 5, 9, 0.9, 2.2, 9.1, 6
    vals = np.where(rng.uniform(size=(rows, cols)) < 0.55, rng.uniform(0.15, 0.8, (rows, cols)), 0)
    vals[:, j] = 0.0
    vals[2, j] = 1.0
    for r in range(rows):
        for k in range(cols):
            ax.add_patch(Rectangle((x0 + k * c, y0 + (rows - 1 - r) * c), c, c,
                                   fc=tint(INK2, vals[r, k]), ec="white", lw=0.35))
    ax.add_patch(Rectangle((x0, y0), cols * c, rows * c, fc="none", ec=INK2, lw=0.6))
    ax.add_patch(Rectangle((x0 + j * c, y0), c, rows * c, fc="none", ec=ORANGE, lw=1.1, zorder=3))
    ax.text(x0, y0 + rows * c + 0.35, "latents", ha="left", va="bottom", fontsize=6, color=INK2)
    ax.text(x0 + (j + 0.5) * c, y0 + rows * c + 0.35, "$j$", ha="center", va="bottom",
            fontsize=7, color=INK)
    ax.text(x0 - 0.5, y0 + rows * c / 2, "variants", ha="right", va="center", fontsize=6,
            color=INK2, rotation=90)
    ax.text(13.6, 12.6, r"$\tilde{x}_{ij} = (x_{ij}-\mu_j)\,/\,d_j$", ha="left", va="center",
            fontsize=8.5, color=INK)
    ax.text(13.6, 10.6, "$\\mu_j$ and $d_j$ from the fitting variants;\n"
            "$d_j$ is set by the convention", ha="left", va="center", fontsize=6, color=INK2,
            linespacing=1.3)

    # groups of conventions, set as a table
    top_rule, mid_rule, bottom_rule = 8.1, 6.95, 0.35
    for yy, lw in ((top_rule, 0.8), (mid_rule, 0.5), (bottom_rule, 0.8)):
        ax.plot([0.3, 38.9], [yy, yy], color=INK2, lw=lw)
    ax.text(1.9, 7.5, "group", ha="left", va="center", fontsize=6, color=INK2)
    ax.text(16.2, 7.5, "conventions", ha="left", va="center", fontsize=6, color=INK2)
    groups = ((ORANGE, "rare latents unbounded", "$z$-score ($d_j=\\sigma_j$), max-abs"),
              (BLUE, "rare latents bounded", "floor, centring, clipping"),
              (MUTED, "representation edited", "support filter, binarized"),
              (BLUE, "selected on validation", "primary analysis"))
    for i, (col, name, members) in enumerate(groups):
        yy = 6.1 - i * 1.6
        ax.add_patch(Rectangle((0.4, yy - 0.38), 0.76, 0.76, fc=col, ec="none"))
        ax.text(1.9, yy, name, ha="left", va="center", fontsize=6.5, color=INK)
        ax.text(16.2, yy, members, ha="left", va="center", fontsize=6.5, color=INK)
        if i < len(groups) - 1:
            ax.plot([0.3, 38.9], [yy - 0.8, yy - 0.8], color=GRID, lw=0.5)


def panel_c(fig) -> None:
    ax = fig.add_axes([0.675, 0.115, 0.305, 0.325])
    style(ax)
    ax.grid(False)
    n_f, ratio = 821, 7.0
    rng = np.random.default_rng(0)
    common = rng.normal(size=60)
    z_fit = np.sqrt(n_f - 1)
    z_test = ratio * np.sqrt(n_f)
    ax.scatter(np.zeros(60) + rng.uniform(-0.12, 0.12, 60), common, s=6, color=GREEN, alpha=0.6,
               linewidths=0)
    ax.scatter([1], [z_fit], s=22, color=ORANGE, zorder=3)
    ax.scatter([2], [z_test], s=22, color=ORANGE, marker="D", zorder=3)
    ax.scatter([2], [z_fit], s=22, facecolors="white", edgecolors=BLUE, marker="D", zorder=3,
               linewidths=0.9)
    ax.annotate("", xy=(2, z_fit * 1.25), xytext=(2, z_test * 0.82),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.8))
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylim(-5, 900)
    ax.set_xlim(-0.5, 2.75)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["common\nlatent", "rare latent,\nfitting variant",
                        "rare latent,\ntest variant"], fontsize=6)
    ax.set_yticks([-3, 0, 3, 10, 100])
    ax.set_yticklabels(["$-3$", "0", "3", "10", "100"], fontsize=6)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("standardized value", fontsize=7, color=INK2)
    ax.text(-0.33, 1.07, "C", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK,
            ha="left", va="baseline")
    ax.text(-0.33 + 0.105, 1.07, "Rare latent under $z$-scoring", transform=ax.transAxes,
            fontsize=8, color=INK, ha="left", va="baseline")
    handles = [Line2D([], [], ls="", marker="o", ms=4.2, color=ORANGE,
                      label=f"$\\sqrt{{n_f-1}}\\approx{z_fit:.0f}$"),
               Line2D([], [], ls="", marker="D", ms=3.8, color=ORANGE,
                      label=f"test value \u2248 {z_test:.0f}"),
               Line2D([], [], ls="", marker="D", ms=3.8, markerfacecolor="white",
                      markeredgecolor=BLUE, markeredgewidth=0.9,
                      label="clipped to the fitting range")]
    ax.legend(handles=handles, loc="upper left", fontsize=6, frameon=False, handletextpad=0.3,
              borderaxespad=0.2, labelspacing=0.45)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    out = args.fig_dir / "figure_design_v19.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
