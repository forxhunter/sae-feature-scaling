#!/usr/bin/env python3
"""Figures 1 and 2 of the revised manuscript, from study13 outputs.

Figure 1: (A) live latents against the smallest live training standard deviation per assay;
(B) median stage costs under per-feature z-scoring and under the convention selected on
validation; (C) median R^2 of the pre-Top-k code and the dense input under each convention.
Figure 2: per-assay paired values behind the medians.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import AQUA, BLUE, GREEN, INK, INK2, ORANGE, style

HERE = Path(__file__).resolve().parent


def k(r, c):
    return f"{r}|{c}|random|11"


def fig1(o: Path, fig_dir: Path) -> None:
    sf = pd.read_csv(o / "study7_stages_fair.csv")
    rp = pd.read_csv(o / "randproj_diagnostics.csv")
    sf = sf.drop(columns=[c for c in sf.columns if c.startswith("R_")]).merge(rp, on="assay")
    w = pd.read_csv(o / "study13_wide_r2.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))

    ax = axes[0]
    style(ax)
    for pre, col, lab in (("R", AQUA, "random projection"), ("P", ORANGE, "pre-Top-$k$ code"),
                          ("T", BLUE, "Top-$k$ code")):
        ax.scatter(sf[f"{pre}_min_sd"], sf[f"{pre}_live"], s=7, color=col, alpha=0.55,
                   linewidths=0, zorder=3)
        ax.scatter([], [], s=12, color=col, linewidths=0, label=lab)
    ax.set_xscale("log")
    top = float(sf.R_live.max())
    ax.set_ylim(-600, top * 1.42)        # room for the legend above the points
    ax.set_yticks(np.arange(0, 17501, 2500))
    ax.legend(loc="upper right", fontsize=6.2, frameon=False, handletextpad=0.1,
              borderaxespad=0.1, labelspacing=0.35)
    ax.set_xlabel("smallest live standard deviation", fontsize=8, color=INK2)
    ax.set_ylabel("live latents", fontsize=8, color=INK2)
    ax.set_title("(A) live latents", fontsize=8.5, color=INK, pad=4)

    ax = axes[1]
    style(ax)
    steps = [("encode", "zscored", "preact"), ("Top-$k$", "preact", "topk"),
             ("dense $-$ Top-$k$", "dense", "topk")]
    y = np.arange(len(steps))
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    for off, c, col, lab in ((-0.17, "z", ORANGE, "per-feature $z$-scoring"),
                             (0.17, "nested", BLUE, "selected on validation")):
        vals = [np.median(w[k(a, c)] - w[k(b, c)]) for _, a, b in steps]
        ax.scatter(vals, y + off, s=26, color=col, zorder=4, linewidths=0, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("median cost in held-out $R^2$", fontsize=8, color=INK2)
    ax.set_title("(B) stage costs", fontsize=8.5, color=INK, pad=4)
    ax.set_ylim(3.3, -0.45)              # room for the legend below the last row
    ax.legend(loc="lower right", fontsize=6.2, frameon=False, handletextpad=0.1,
              borderaxespad=0.1, labelspacing=0.35)

    ax = axes[2]
    style(ax)
    convs = [("$z$-scored", "z"), ("max-abs", "maxabs"), ("clip val. and test", "zclip"),
             ("floor, $q=0.25$", "floor0.25"), ("5% support", "sup5"), ("centre only", "center"),
             ("binarized", "binary"), ("selected", "nested")]
    y = np.arange(len(convs))
    for i, (_, c) in enumerate(convs):
        ax.scatter(w[k("dense", c)].median(), i, s=22, marker="|", color=GREEN, zorder=4,
                   linewidths=1.6)
        ax.scatter(w[k("preact", c)].median(), i, s=24, color=ORANGE if c in ("z", "maxabs")
                   else BLUE, zorder=5, linewidths=0)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in convs], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("median held-out $R^2$", fontsize=8, color=INK2)
    ax.set_title("(C) pre-Top-$k$ code vs dense", fontsize=8.5, color=INK, pad=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_scaling_v18.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig2(o: Path, fig_dir: Path) -> None:
    w = pd.read_csv(o / "study13_wide_r2.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.4))
    tr = lambda v: np.sign(v) * np.log10(1 + np.abs(v) * 10) / 1.0  # symmetric log for R^2

    ax = axes[0]
    style(ax)
    xz, xc = w[k("preact", "z")], w[k("preact", "zclip_rare")]
    ax.scatter(np.maximum(xz, -1), xc, s=8, color=ORANGE, alpha=0.7, linewidths=0, zorder=3)
    ax.plot([-1, 1], [-1, 1], color=INK2, lw=0.7)
    ax.set_xlim(-1.05, 0.95)
    ax.set_ylim(-0.1, 0.95)
    ax.set_xlabel("$z$-scored (values below $-1$ at $-1$)", fontsize=7.5, color=INK2)
    ax.set_ylabel("rare columns clipped", fontsize=7.5, color=INK2)
    ax.set_title("(A) pre-Top-$k$ code, $R^2$", fontsize=8.5, color=INK, pad=4)

    for ax, (a, b, title) in zip(axes[1:], (("preact", "topk", "(B) Top-$k$ step cost"),
                                            ("dense", "topk", "(C) dense $-$ Top-$k$"))):
        style(ax)
        dz = (w[k(a, "z")] - w[k(b, "z")]).clip(-1, 1)
        dn = w[k(a, "nested")] - w[k(b, "nested")]
        ax.scatter(dz, dn, s=8, color=BLUE, alpha=0.7, linewidths=0, zorder=3)
        lo = min(dz.min(), dn.min()) - 0.02
        hi = max(dz.max(), dn.max()) + 0.02
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7)
        ax.axhline(0, color=GREEN, lw=0.6)
        ax.axvline(0, color=GREEN, lw=0.6)
        ax.set_xlabel("per-feature $z$", fontsize=7.5, color=INK2)
        ax.set_ylabel("selected on validation", fontsize=7.5, color=INK2)
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_per_assay_v18.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--fig-dir", type=Path, default=HERE / "outputs")
    a = ap.parse_args()
    fig1(a.out_dir, a.fig_dir)
    fig2(a.out_dir, a.fig_dir)


if __name__ == "__main__":
    main()
