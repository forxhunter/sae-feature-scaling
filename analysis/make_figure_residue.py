#!/usr/bin/env python3
"""Figure of the per-residue classification probes (E10), from outputs/study26_summary.csv.

Three-state accuracy on CB513 against the number of training proteins, mean over three
draws, for the dense activation of ESM-2 650M layer 24, the released InterPLM L1 code and
the released InterProt Top-k code: without scaling (solid), with per-feature z-scoring
(dashed) and with z-scoring and clipped held-out values (dotted). (A) C selected on
validation log-loss from the grid of the plan (1e-4 to 1e2); (B) from the extended grid
(1e-8 to 1e2); (C) C = 1.

Output: <fig-dir>/figure_residue_v20.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from make_figures import BLUE, GREEN, INK, INK2, ORANGE, style

O = Path(__file__).resolve().parent / "outputs"
SIZES = [10, 30, 100, 300, 1000]
REPS = (("dense", "dense input", GREEN), ("l1", "$L_1$ code (InterPLM)", ORANGE),
        ("topk", "Top-$k$ code (InterProt)", BLUE))
CONVS = (("none", "-", "no scaling"), ("z", "--", "per-feature $z$-scoring"),
         ("zclip", ":", "$z$-scoring, held-out values clipped"))
BASE_LS = (0, (6, 2, 1, 2))      # dash-dot: the share of the largest class


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", type=Path, default=O)
    args = ap.parse_args()
    V = {n: pd.read_csv(O / f"{n}_summary.csv") for n in ("study26", "study26_wide")}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.17, wspace=0.06)
    for ax, name, which, title in (
            (axes[0], "study26", "selected", "A  $C$ selected, $10^{-4}$ to $10^{2}$"),
            (axes[1], "study26_wide", "selected", "B  $C$ selected, $10^{-8}$ to $10^{2}$"),
            (axes[2], "study26", "default", "C  $C=1$")):
        v = V[name]
        v = v[v.metric == "acc"]
        style(ax)
        for rep, lab, col in REPS:
            for conv, ls, _ in CONVS:
                g = v[(v.which == which) & (v.rep == rep) & (v.conv == conv)].set_index("size")
                y = [g.value[s] for s in SIZES]
                print(name, which, rep, conv, " ".join(f"{t:.4f}" for t in y))
                ax.plot(SIZES, y, ls, color=col, lw=1.3, marker="o", ms=2.6,
                        markerfacecolor=col if conv == "none" else "white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([f"{s:,}" for s in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("training proteins", fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left", fontsize=7.5, color=INK)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.axhline(0.427, color=INK2, lw=0.7, ls=BASE_LS, zorder=0)
    axes[0].set_ylabel("accuracy on CB513", fontsize=7.5, color=INK2)
    axes[0].set_ylim(0.38, 0.81)
    h = [plt.Line2D([], [], color=c, lw=1.6, label=l) for _, l, c in REPS]
    h += [plt.Line2D([], [], color=INK2, lw=1.2, ls=ls, label=l) for _, ls, l in CONVS]
    h += [plt.Line2D([], [], color=INK2, lw=0.7, ls=BASE_LS, label="share of the largest class")]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=6.5, frameon=False,
               columnspacing=1.3, handlelength=2.4, bbox_to_anchor=(0.53, 1.0))
    fig.savefig(args.fig_dir / "figure_residue_v20.pdf")
    fig.savefig(args.fig_dir / "figure_residue_v20.png", dpi=200)
    print("wrote", args.fig_dir / "figure_residue_v20.pdf")


if __name__ == "__main__":
    main()
