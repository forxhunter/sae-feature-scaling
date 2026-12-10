#!/usr/bin/env python3
"""Figures for the manuscript, generated from the authoritative outputs only.

Every panel reads ``outputs/*.csv`` produced by ``run_single_pass_evaluation.py``
and ``analyze_statistics.py``. Nothing is hard-coded, which is the defect that
made the earlier figures untraceable: their values lived in literal arrays inside
the plotting script rather than in an analysis output.

Forms follow the job each panel does:

* feature-group composition is a magnitude comparison over a small categorical
  set, drawn as per-seed dots with a mean marker so the spread across splits is
  visible rather than hidden in an error bar;
* the confirmatory comparison is a polarity question against a fixed reference,
  drawn as paired differences with 95% intervals against a zero line;
* the budget sweep is change over an ordered variable, drawn as lines.

Colors are assigned by identity in a fixed order from a CVD-validated categorical
palette, never cycled. Every series is directly labeled or legended, which also
supplies the relief the palette's contrast warning requires.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

# CVD-validated categorical slots, assigned to entities in a fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e3e2de"

DATASET_ORDER = ["oxda", "kras", "pten", "rbd"]
DATASET_LABEL = {"oxda": "OXDA", "kras": "KRAS", "pten": "PTEN", "rbd": "RBD"}

GROUP_COLOR = {
    "n_shared_positive": BLUE,
    "n_shared_negative": ORANGE,
    "n_antagonistic": AQUA,
    "n_objective_specific": YELLOW,
}
GROUP_LABEL = {
    "n_shared_positive": "shared-positive",
    "n_shared_negative": "shared-negative",
    "n_antagonistic": "antagonistic",
    "n_objective_specific": "objective-specific",
}

METHOD_LABEL = {
    "sae_featureboost": "SAE-FeatureBoost",
    "dense_l60_objective_only": "dense layer 60, objectives only",
    "dense_l60_matched": "dense layer 60, + groups",
    "dense_objective_only": "dense final layer, objectives only",
    "dense_matched": "dense final layer, + groups",
    "sae_featureboost_plus_plm": "+ plausibility",
    "coefficient_weighted": "coefficient-weighted",
    "random_sparse": "random sparse",
    "shuffled_group": "shuffled group",
    "shared_negative": "shared-negative reward",
    "antagonistic_reward": "antagonistic reward",
    "objective_plus_plm": "objective + plausibility",
}
METHOD_ORDER = list(METHOD_LABEL)
# Two arms carry the argument and are highlighted: the method itself, and the
# layer-60 dense objective-only arm, which is the contrast that isolates the sparse
# coding without also adding group terms.
HIGHLIGHT = {"sae_featureboost": BLUE, "dense_l60_objective_only": ORANGE}
CURVE_COLOR = {
    "objective_only": INK2,
    "sae_featureboost": BLUE,
    "dense_l60_objective_only": ORANGE,
    "random_sparse": AQUA,
    "shuffled_group": YELLOW,
}


def style(ax):
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=7.5, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def fig_workflow(fig_dir: Path) -> None:
    """Study design: one representation, two comparisons, two bodies of data.

    An earlier version drew only the SAE-FeatureBoost ranking pipeline and labelled it the
    study design. That method is now one part of the paper rather than its subject, and a
    design figure that omits the representation audit misdescribes what was done.
    """
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch

    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, sub, colour):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6",
            facecolor=colour, alpha=0.13, edgecolor=colour, linewidth=1.3))
        ax.text(x + w / 2, y + h * (0.66 if sub else 0.5), title, ha="center",
                va="center", fontsize=7.6, color=INK, fontweight="bold")
        if sub:
            ax.text(x + w / 2, y + h * 0.24, sub, ha="center", va="center",
                    fontsize=6.4, color=INK2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1.1,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    # Shared representation
    box(0, 27, 21, 11, "ESMC-6B layer 60", "2,560 dims at the\nmutated residue", BLUE)
    box(27, 27, 21, 11, "Pretrained SAE", "16,384 features,\ntop-64", BLUE)
    arrow(21, 32.5, 27, 32.5)

    # Upper track: the representation audit
    box(56, 30, 44, 12, "Representation audit  (84 assays, 73 proteins)",
        "encoder split into its three steps; each fitted under\n"
        "per-feature $z$-scoring and under a variance floor,\n"
        "against a layer-60 dense control", ORANGE)
    arrow(48, 34, 56, 36)

    # Lower track: the multi-objective application
    box(56, 12, 44, 12, "Multi-objective selection  (4 paired libraries)",
        "coefficient-sign feature groups enter a ranking\n"
        "utility; single-pass reranking against an\n"
        "objective-only baseline", AQUA)
    arrow(48, 31, 56, 18)

    box(56, 0, 44, 8, "Every number regenerated from released per-assay outputs",
        "", GREEN)
    arrow(78, 12, 78, 8)
    arrow(78, 30, 78, 8)

    ax.text(50, 43, "One representation, two comparisons: what the recoding costs, "
            "and whether its structure helps a ranking",
            ha="center", va="center", fontsize=6.8, color=MUTED, style="italic")

    fig.tight_layout()
    fig.savefig(fig_dir / "figure_workflow_v16.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_scaling(out_dir: Path, fig_dir: Path) -> None:
    """The paper's central finding, in three panels.

    Every other figure in this manuscript illustrates the multi-objective method that did
    not work. This one carries the result the paper is about: (a) shows the pathology
    rather than asserting it, (b) shows what it does to the stage decomposition, and
    (c) shows that fixes which do not sparsify recover the ground top-k appeared to.
    """
    sf = pd.read_csv(out_dir / "study7_stages_fair.csv")
    # Random-projection diagnostics from the reproducible (crc32-seeded) draw used in study10.
    rp = pd.read_csv(out_dir / "randproj_diagnostics.csv")
    sf = sf.drop(columns=[c for c in sf.columns if c.startswith("R_")]).merge(rp, on="assay")

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))

    # (a) Why the division is unsafe: the encoder's live columns reach standard
    # deviations five orders of magnitude below the random projection's.
    ax = axes[0]
    style(ax)
    for tag, pre, col, lab in (("R", "R", AQUA, "random projection"),
                               ("P", "P", ORANGE, "pre-Top-$k$ code"),
                               ("T", "T", BLUE, "Top-$k$ code")):
        ax.scatter(sf[f"{pre}_min_sd"], sf[f"{pre}_live"], s=7, color=col,
                   alpha=0.55, linewidths=0, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("smallest live standard deviation", fontsize=8, color=INK2)
    ax.set_ylabel("live columns", fontsize=8, color=INK2)
    ax.set_title("(A) live latents", fontsize=8.5, color=INK, pad=4)
    # Labelled directly beside each cluster. Every legend position tried ("upper left",
    # "center right", lower middle) put its text on top of one of the three clusters.
    top = float(sf.R_live.max())
    ax.set_ylim(-600, top * 1.16)
    ax.text(float(np.median(sf.R_min_sd)), top * 1.08, "random projection",
            fontsize=6.2, color=AQUA, ha="center", va="center")
    ax.text(float(sf.P_min_sd.min()), 600, "pre-Top-$k$ code",
            fontsize=6.2, color=ORANGE, ha="left", va="center")
    ax.text(float(np.median(sf.T_min_sd)), float(sf.T_live.max()) + 1800, "Top-$k$ code",
            fontsize=6.2, color=BLUE, ha="center", va="center")

    # (b) The decomposition under each scaling. Medians with protein-clustered
    # intervals, matching tab:stages.
    ax = axes[1]
    style(ax)
    steps = [("standardize", sf.dense - sf.zscored, sf.dense - sf.zscored),
             ("encode", sf.zscored - sf.preact_z, sf.zscored - sf.preact_floor),
             ("Top-$k$", sf.preact_z - sf.topk_z, sf.preact_floor - sf.topk_floor)]
    y = np.arange(len(steps))
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    for off, key, col, lab in ((-0.17, 1, ORANGE, "per-feature $z$"),
                               (0.17, 2, BLUE, "variance floor")):
        vals = [np.median(s[key]) for s in steps]
        ax.scatter(vals, y + off, s=26, color=col, zorder=4, label=lab, linewidths=0)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("cost in held-out $R^2$", fontsize=8, color=INK2)
    ax.set_title("(B) stage costs", fontsize=8.5, color=INK, pad=4)
    # Labelled directly on the encode row, where the two conventions are furthest apart.
    # The panel is too narrow for a legend: every position tried covered a point.
    enc_z, enc_f = np.median(steps[1][1]), np.median(steps[1][2])
    ax.text(enc_z, 1 - 0.45, "per-feature $z$", fontsize=6.2, color=ORANGE,
            ha="right", va="center")
    ax.text(enc_f + 0.04, 1 + 0.17, "variance floor", fontsize=6.2, color=BLUE,
            ha="left", va="center")

    # (c) Fixes that do not sparsify, against top-k and against dense.
    ax = axes[2]
    style(ax)
    # Plain "%": matplotlib renders text without LaTeX here, so "5\\%" printed the
    # backslash on the published figure.
    # Pre-Top-k code under each treatment, from the scaling matrix (study10), whose
    # z-scored, floored, centred and 5%-support values reproduce study6 exactly.
    wm = pd.read_csv(out_dir / "study10_wide.csv", index_col=0)
    arms = [("$z$-scored", "preact|z|random"), ("clip test values", "preact|zclip|random"),
            ("5% support", "preact|sup5|random"), ("variance floor", "preact|floor0.25|random"),
            ("centre only", "preact|center|random"), ("Top-$k$, $z$-scored", "topk|z|random")]
    y = np.arange(len(arms))
    dmed = wm["dense|z|random"].median()
    ax.axvline(dmed, color=GREEN, lw=1.2, ls="--", zorder=2)
    ax.text(dmed - 0.015, 0, "dense", fontsize=6.2, color=GREEN, ha="right",
            va="center")
    for i, (lab, col) in enumerate(arms):
        c = ORANGE if i in (0, len(arms) - 1) else BLUE
        ax.scatter(max(wm[col].median(), -0.1), i, s=26, color=c, zorder=4, linewidths=0)
    ax.set_xlim(-0.12, None)
    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("median held-out $R^2$", fontsize=8, color=INK2)
    ax.set_title("(C) pre-Top-$k$ code", fontsize=8.5, color=INK, pad=4)

    fig.tight_layout()
    fig.savefig(fig_dir / "figure_scaling_v17.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_feature_groups(out_dir: Path, fig_dir: Path) -> None:
    g = pd.read_csv(out_dir / "feature_groups.csv")
    tau = sorted(g.tau_quantile.unique())[0]
    g = g[g.tau_quantile == tau]
    cols = list(GROUP_COLOR)

    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.4), sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        sub = g[g.dataset == ds]
        style(ax)
        for x, col in enumerate(cols):
            vals = sub[col].to_numpy(float)
            jitter = ((pd.Series(range(len(vals))) % 7) - 3) / 22.0
            ax.scatter(x + jitter, vals, s=9, color=GROUP_COLOR[col],
                       alpha=0.55, linewidths=0, zorder=3)
            ax.plot([x - 0.28, x + 0.28], [vals.mean()] * 2,
                    color=GROUP_COLOR[col], linewidth=2, solid_capstyle="round", zorder=4)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["SP", "SN", "A", "OS"], fontsize=7.5)
        ax.set_title(DATASET_LABEL[ds], fontsize=8.5, color=INK, pad=4)
        ax.set_xlim(-0.6, len(cols) - 0.4)
        # The objective-specific group is an order of magnitude larger than the
        # rest; a linear axis would flatten the three groups the paper is about.
        # symlog keeps zero, which the antagonistic group reaches on some splits.
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, 1000)
    axes[0].set_ylabel("features assigned", fontsize=8, color=INK2)
    handles = [Line2D([], [], color=GROUP_COLOR[c], lw=2, label=GROUP_LABEL[c]) for c in cols]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.03), labelcolor=INK2)
    fig.suptitle(f"Feature-group sizes across 20 splits (threshold at the {tau:.0%} "
                 "coefficient quantile)", fontsize=9, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_feature_groups_v16.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_primary_effects(out_dir: Path, fig_dir: Path, endpoint: str) -> None:
    prim = pd.read_csv(out_dir / "statistics_primary.csv")
    sec = pd.read_csv(out_dir / "statistics_secondary.csv")
    both = pd.concat([prim, sec], ignore_index=True)
    both = both[both.endpoint == endpoint]

    methods = [m for m in METHOD_ORDER if m in set(both.method)]
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.9), sharex=True, sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        style(ax)
        sub = both[both.dataset == ds].set_index("method")
        ax.axvline(0, color=MUTED, linewidth=1, zorder=2)
        for y, m in enumerate(methods):
            if m not in sub.index:
                continue
            r = sub.loc[m]
            colour = HIGHLIGHT.get(m, INK2)
            size = 26 if m in HIGHLIGHT else 16
            ax.plot([r.ci_low, r.ci_high], [y, y], color=colour, linewidth=1.6,
                    solid_capstyle="round", alpha=0.85, zorder=3)
            ax.scatter([r.mean_difference], [y], s=size, color=colour,
                       zorder=4, linewidths=0.8, edgecolors="white")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([METHOD_LABEL[m] for m in methods], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(DATASET_LABEL[ds], fontsize=8.5, color=INK, pad=4)
        ax.tick_params(axis="x", labelsize=7.5)
    fig.supxlabel("difference in joint top-decile precision vs objective-only",
                  fontsize=8, color=INK2, y=-0.04)
    fig.suptitle("Paired difference in joint top-decile precision at K = 24, "
                 "with 95% bootstrap intervals", fontsize=9, color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_primary_effects_v16.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_budget_curves(out_dir: Path, fig_dir: Path, budgets) -> None:
    ep = pd.read_csv(out_dir / "split_level_endpoints.csv")
    shown = [m for m in CURVE_COLOR if m in set(ep.method)]

    # Narrower than the other panels: this figure carries a full-width legend below the
    # axes, and bbox_inches="tight" grows the saved box to the legend's width rather than
    # the axes' width. At 6.8 in the result exceeded the 504 pt JCIM ceiling.
    fig, axes = plt.subplots(1, 4, figsize=(6.1, 2.4), sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        style(ax)
        sub = ep[ep.dataset == ds]
        for m in shown:
            ys = [sub[sub.method == m][f"joint_precision_at_{K}"].mean() for K in budgets]
            if m == "objective_only":
                # Drawn as a wide halo underneath: the SAE curve sits on top of it
                # almost exactly, and a same-width line would simply be hidden.
                ax.plot(budgets, ys, color=CURVE_COLOR[m], linewidth=5, alpha=0.35,
                        solid_capstyle="round", zorder=2)
            else:
                ax.plot(budgets, ys, color=CURVE_COLOR[m], linewidth=1.8,
                        marker="o", markersize=4, solid_capstyle="round", zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(K) for K in budgets], fontsize=7.5)
        ax.set_xlabel("assay budget K", fontsize=7.5, color=INK2)
        ax.set_title(DATASET_LABEL[ds], fontsize=8.5, color=INK, pad=4)
    axes[0].set_ylabel("joint top-decile precision", fontsize=8, color=INK2)
    handles = [Line2D([], [], color=CURVE_COLOR[m], lw=5 if m == "objective_only" else 1.8,
                      alpha=0.35 if m == "objective_only" else 1.0,
                      label="objective only" if m == "objective_only" else METHOD_LABEL[m])
               for m in shown]
    # Wrapped to two rows. On one row the legend is wider than the axes, and since the
    # figure is saved with bbox_inches="tight" the saved width tracks the legend rather
    # than figsize, which held this figure above the 504 pt JCIM ceiling no matter how
    # much the nominal width was reduced.
    ncol = max(1, (len(shown) + 1) // 2)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.14), labelcolor=INK2)
    fig.suptitle("Selection quality against assay budget, mean over 20 splits",
                 fontsize=9, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_budget_curves_v16.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_semantics(out_dir: Path, fig_dir: Path) -> None:
    """The dissociation, as one panel per half.

    Left: where each group fires, against the library baseline and the size-matched
    null. Right: what the same groups do to selection. Reads the analysis outputs at
    draw time, like the other figures, so neither panel can drift from its source.
    """
    sem = pd.read_csv(out_dir / "group_semantics.csv")
    ep = pd.read_csv(out_dir / "split_level_endpoints.csv")
    libs = ["oxda", "kras", "pten", "rbd"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))

    ax = axes[0]
    x = np.arange(len(libs))
    for off, (grp, col, lab) in enumerate([
            ("shared_positive", AQUA, "shared-positive"),
            ("antagonistic", BLUE, "antagonistic")]):
        s = sem[sem.group == grp].set_index("dataset").reindex(libs)
        ax.bar(x + (off - 0.5) * 0.34, s.observed, 0.32, color=col, label=lab,
               zorder=3)
    base = sem.drop_duplicates("dataset").set_index("dataset").reindex(libs)
    ax.plot(x, base.mean_site_correlation, "_", color=INK, markersize=22,
            markeredgewidth=2, label="library baseline", zorder=4)
    ax.axhline(0, color=GRID, linewidth=0.8, zorder=1)
    style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in libs])
    ax.set_ylabel("objective correlation\nwhere the group fires", fontsize=8)
    ax.set_title("Antagonistic features find tradeoff sites", fontsize=8.5,
                 color=INK, pad=6)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")

    ax = axes[1]
    piv = ep.pivot_table(index=["dataset", "seed"], columns="method",
                         values="joint_precision_at_24")
    for i, lib in enumerate(libs):
        d = piv.loc[lib]
        diff = (d["sae_featureboost"] - d["objective_only"]).to_numpy()
        ax.scatter(np.full(len(diff), i) + np.linspace(-0.16, 0.16, len(diff)),
                   diff, s=9, color=BLUE, alpha=0.75, zorder=3, linewidths=0)
        ax.plot([i - 0.24, i + 0.24], [diff.mean()] * 2, color=INK, linewidth=1.8,
                zorder=4)
    ax.axhline(0, color=INK2, linewidth=1.0, zorder=2)
    style(ax)
    ax.set_xticks(range(len(libs)))
    ax.set_xticklabels([l.upper() for l in libs])
    ax.set_ylabel("change in precision at $K=24$", fontsize=8)
    ax.set_title("The same groups do not improve selection", fontsize=8.5,
                 color=INK, pad=6)

    fig.tight_layout()
    fig.savefig(fig_dir / "figure_semantics_v16.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_toc(out_dir: Path, fig_dir: Path) -> None:
    """Table-of-contents graphic: the paper's finding in one wide, low panel.

    Replaces a graphic titled "Sparse features locate tradeoff-prone sites", which stated
    a claim this study withdrew.
    """
    sf = pd.read_csv(out_dir / "study7_stages_fair.csv")
    steps = [("encode", sf.zscored - sf.preact_z, sf.zscored - sf.preact_floor),
             ("top-$k$", sf.preact_z - sf.topk_z, sf.preact_floor - sf.topk_floor)]

    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    y = np.arange(len(steps))
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
    ax.barh(y - 0.19, [np.median(a) for _, a, _ in steps], 0.36,
            color=ORANGE, label="as usually fitted", zorder=3)
    ax.barh(y + 0.19, [np.median(b) for _, _, b in steps], 0.36,
            color=BLUE, label="scaled for sparsity", zorder=3)
    style(ax)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in steps], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("cost in held-out $R^2$", fontsize=7)
    ax.set_title("Most of the cost is a feature-scaling artifact,\nnot the sparse coding",
                 fontsize=7.5, color=INK, pad=4)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_toc_v16.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    # Write to the directory the paper's \graphicspath points at. Defaulting to the old
    # repository-level figures/ let regenerated artwork land where nothing included it,
    # so the manuscript kept compiling against whatever was already on disk.
    # Default: every manuscript copy's figures/ directory. The old default named
    # final_paper/, which was renamed away, so a plain run created an empty directory
    # and the manuscripts kept compiling against stale artwork.
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--endpoint", default="joint_precision_at_24")
    ap.add_argument("--budgets", type=int, nargs="+", default=[12, 24, 48, 96])
    args = ap.parse_args()
    if args.fig_dir is None:
        copies = sorted(m.parent / "figures" for m in
                        (HERE.parent / "paper_rewriting_output").glob("*/main.tex"))
        if not copies:
            raise SystemExit("no manuscript figures/ directory found; pass --fig-dir")
        args.fig_dir, extra = copies[0], copies[1:]
    else:
        extra = []
    if not args.fig_dir.exists():
        raise SystemExit(f"{args.fig_dir} does not exist; refusing to create it")

    fig_workflow(args.fig_dir)
    fig_scaling(args.out_dir, args.fig_dir)
    fig_feature_groups(args.out_dir, args.fig_dir)
    fig_primary_effects(args.out_dir, args.fig_dir, args.endpoint)
    fig_budget_curves(args.out_dir, args.fig_dir, args.budgets)
    # fig_semantics is intentionally not generated. Its panels are titled for the
    # claim that antagonistic features find tradeoff sites, which this study
    # withdrew; the Results section it would accompany is now titled "The
    # antagonistic group fails its own control". The function is retained for
    # reference but publishing its output would contradict the text.
    fig_toc(args.out_dir, args.fig_dir)
    import shutil
    made = ("figure_scaling_v17.pdf", "figure_feature_groups_v16.pdf",
            "figure_primary_effects_v16.pdf", "figure_budget_curves_v16.pdf")
    for d in extra:
        for f in made:
            shutil.copy2(args.fig_dir / f, d / f)
    print(f"wrote figures to {args.fig_dir}" +
          (f" and copied them to {len(extra)} other manuscript copy" if extra else ""))


if __name__ == "__main__":
    main()
