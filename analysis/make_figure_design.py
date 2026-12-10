#!/usr/bin/env python3
"""Figure 1 of the revised manuscript: study design.

(A) the representations that are probed, for the two SAE families;
(B) the probe protocol and the scaling conventions;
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from make_figures import AQUA, BLUE, GREEN, INK, INK2, ORANGE, style

HERE = Path(__file__).resolve().parent


def box(ax, x, y, w, h, text, color, fs=6.6, fill=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=color if fill else "white", ec=color, lw=0.8,
                                alpha=0.16 if fill else 1.0, clip_on=False))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc="none", ec=color, lw=0.8, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, label=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color=INK2, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, y0 + 0.035, label, ha="center", va="bottom", fontsize=5.6,
                color=INK2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    fig = plt.figure(figsize=(6.9, 4.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.25, 1.0],
                          hspace=0.22, wspace=0.16, left=0.02, right=0.98, top=0.95, bottom=0.09)

    # ---------------- (A) representations ----------------
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(A) representations probed, taken at the mutated residue", fontsize=8.5,
                 color=INK, loc="left", pad=3)
    h, y1, y2 = 0.26, 0.60, 0.12
    box(ax, 0.00, y1, 0.17, h, "ESMC-6B\nblocks 20, 40, 60, 70", INK2)
    box(ax, 0.23, y1, 0.13, h, "dense input\n$\\mathbf{h}$, 2,560", GREEN)
    box(ax, 0.42, y1, 0.13, h, "standardized\n$\\mathbf{t}$, 2,560", GREEN)
    box(ax, 0.61, y1, 0.16, h, "pre-Top-$k$ code\n$\\mathbf{u}$, 16,384", ORANGE)
    box(ax, 0.83, y1, 0.17, h, "released Top-$k$ code\n$\\mathbf{a}$, 64 nonzero", BLUE)
    arrow(ax, 0.17, y1 + h / 2, 0.23, y1 + h / 2)
    arrow(ax, 0.36, y1 + h / 2, 0.42, y1 + h / 2, "per token")
    arrow(ax, 0.55, y1 + h / 2, 0.61, y1 + h / 2, "encode")
    arrow(ax, 0.77, y1 + h / 2, 0.83, y1 + h / 2, "Top-$k$")
    box(ax, 0.00, y2, 0.17, h, "ESM-2 650M\nlayers 18, 24, 30", INK2)
    box(ax, 0.23, y2, 0.13, h, "dense input\n$\\mathbf{h}$, 1,280", GREEN)
    box(ax, 0.61, y2, 0.39, h, "released $L_1$ code $\\mathbf{f}$, 10,240, no sparsity cut", ORANGE)
    arrow(ax, 0.17, y2 + h / 2, 0.23, y2 + h / 2)
    arrow(ax, 0.36, y2 + h / 2, 0.61, y2 + h / 2, "encode")
    ax.text(0.69, y1 - 0.075, "many rare latents", fontsize=5.8, color=ORANGE, ha="center")
    ax.text(1.005, y1 - 0.075, "fewer rare latents, strongly active", fontsize=5.8, color=BLUE,
            ha="right")
    ax.text(0.805, y2 - 0.075, "many rare latents", fontsize=5.8, color=ORANGE, ha="center")

    # ---------------- (B) probe protocol ----------------
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(B) ridge probe and scaling conventions", fontsize=8.5, color=INK, loc="left",
                 pad=3)
    box(ax, 0.00, 0.74, 0.30, 0.20, "84 assays\n73 proteins", INK2)
    box(ax, 0.35, 0.74, 0.30, 0.20, "5 random folds\n15% validation", INK2)
    box(ax, 0.70, 0.74, 0.30, 0.20, "held-out $R^2$\nand Spearman", INK2)
    arrow(ax, 0.30, 0.84, 0.35, 0.84)
    arrow(ax, 0.65, 0.84, 0.70, 0.84)
    ax.text(0.0, 0.62, "column $j$ is centred and divided by $d_j$", fontsize=6.6, color=INK)
    box(ax, 0.00, 0.33, 0.47, 0.23,
        "rare latents unbounded\n$z$-score ($d_j=\\sigma_j$), max-abs", ORANGE, fs=6.2)
    box(ax, 0.53, 0.33, 0.47, 0.23,
        "rare latents bounded\nfloor, centring, clipping", BLUE, fs=6.2)
    box(ax, 0.00, 0.03, 0.47, 0.23,
        "representation edited\nsupport filter, binarized", INK2, fs=6.2)
    box(ax, 0.53, 0.03, 0.47, 0.23,
        "selected on validation\n(primary)", BLUE, fs=6.2)

    # ---------------- (C) leverage illustration ----------------
    ax = fig.add_subplot(gs[1, 1])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.075, pos.y0 + 0.035, pos.width - 0.085, pos.height - 0.045])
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
    ax.scatter([2], [z_fit], s=22, facecolors="none", edgecolors=BLUE, marker="D", zorder=3,
               linewidths=0.9)
    ax.annotate("", xy=(2, z_fit * 1.25), xytext=(2, z_test * 0.82),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.8))
    ax.text(2.12, np.sqrt(z_fit * z_test), "clipped", fontsize=5.8, color=BLUE, va="center")
    ax.text(1.0, z_fit * 1.6, f"$\\sqrt{{n_f-1}}\\approx{z_fit:.0f}$", fontsize=6, color=ORANGE,
            ha="center")
    ax.text(2.0, z_test * 1.45, f"$\\approx{z_test:.0f}$", fontsize=6, color=ORANGE, ha="center")
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylim(-5, 900)
    ax.set_xlim(-0.5, 2.75)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["common\nlatent", "rare latent,\nfitting variant", "rare latent,\ntest variant"],
                       fontsize=6)
    ax.set_yticks([-3, 0, 3, 10, 100])
    ax.set_yticklabels(["$-3$", "0", "3", "10", "100"], fontsize=6)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("standardized value", fontsize=7.5, color=INK2)
    ax.set_title("(C) a rare latent under $z$-scoring", fontsize=8.5, color=INK, loc="left",
                 pad=4)
    out = args.fig_dir / "figure_design_v19.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
