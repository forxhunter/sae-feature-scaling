#!/usr/bin/env python3
"""Summary figure of the re-runs of published pipelines.

For each published pipeline that standardizes SAE latents and was re-run, the figure shows
the change of that pipeline's own metric, relative to its published scaling, when the
standardized held-out values are clipped to the fitting range and when the latents are
centred only: the mean over the splits or folds of the pipeline and the range over them.
All metrics are on a scale from 0 to 1 (accuracies as fractions). A pipeline whose result
files are missing is left out. Rows are ordered by the mean change under clipping. Every
plotted value is printed and written to outputs/figure_pipelines_numbers.txt.

rows() is also used by make_tables_round7.py for the summary table of the ESI.

Output: <fig-dir>/figure_pipelines_v21.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import BLUE, INK, INK2, MUTED, ORANGE, style

O = Path(__file__).resolve().parent / "outputs"


def stat(d) -> tuple[float, float, float]:
    d = np.asarray(d, dtype=float)
    return float(d.mean()), float(d.min()), float(d.max())


def prediction(stage: str, pid: str) -> str:
    p = O / "audit7_predictions.csv"
    if not p.exists():
        return ""
    d = pd.read_csv(p)
    d = d[(d.stage == stage) & (d.prediction == pid)]
    return "" if d.empty else {"yes": "held", "no": "failed"}[d.holds.iloc[0]]


def row_lown():
    p, q = O / "lownsae_summary.csv", O / "audit7_lown" / "results.csv"
    if not p.exists() or not q.exists():
        return None
    w = pd.read_csv(p).pivot_table(index=["dataset", "train_size"], columns="conv", values="sae")
    c = pd.read_csv(q)
    c = c[c.model == "sae"].pivot_table(index=["dataset", "train_size"], columns="conv", values="test_spearman")
    if len(c) != len(w) or not np.allclose(c["standard"].to_numpy(), w["standard"].to_numpy(), atol=1e-9):
        raise SystemExit("low-N: the run with every column clipped does not match the earlier run")
    return dict(key="lown", name="Low-$N$ fitness probes", detail="mean-pooled Top-$k$ code; Spearman $\\rho$, 30 cells",
                cite="tsui2025lowN", rows="protein, mean-pooled Top-$k$ code", readout="ridge", metric="Spearman $\\rho$",
                unit="30 cells", published=None, rerun=float(w["standard"].mean()),
                clip=stat(c["clip_all"] - c["standard"]), center=stat(w["center"] - w["standard"]), pred=prediction("B5", "a"))


def row_np(layer: int, n: int, name: str, code: str):
    p = O / "audit6_np" / ("probe_results.csv" if layer == 18 else "probe_results_l60.csv")
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d.n_features == n]
    w = d.pivot_table(index="fold", columns="arm", values="test_accuracy") / 100
    pub = d[d.arm == "std"].published_test_accuracy.mean() / 100
    return dict(key=f"np{layer}", name=name, detail=f"max-pooled, {n} latents; accuracy, 10 folds",
                cite="kulikova2026neuropeptide", rows=f"sequence, max-pooled {code} code, {n} latents", readout="logistic",
                metric="accuracy", unit="10 folds", published=float(pub), rerun=float(w["std"].mean()),
                clip=stat(w["std_clip"] - w["std"]), center=stat(w["center"] - w["std"]), pred="held" if layer == 18 else "")


def row_enz():
    p = O / "audit7_enz" / "confirm_padded.csv"
    if not p.exists():
        return None
    w = pd.read_csv(p).pivot_table(index="seed", columns="arm", values="top1")
    if len(w) < 20 or w[["std", "std_clip", "center"]].isna().any().any():
        return None
    return dict(key="enz", name="Enzyme subclass", detail="mean-pooled Top-$k$ code; top-1 accuracy, 20 splits",
                cite="hu2026enzyme", rows="protein, mean-pooled Top-$k$ code, 16{,}384 latents", readout="logistic",
                metric="top-1 accuracy", unit="20 splits", published=0.8337, rerun=float(w["std"].mean()),
                clip=stat(w["std_clip"] - w["std"]), center=stat(w["center"] - w["std"]), pred=prediction("A1", "a"))


def row_boltz():
    p = O / "audit7_boltz" / "probe_sae.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[(d.concept_set == "secondary") & (d.layer == 47)]
    w = d.pivot_table(index=["representation", "concept"], columns="arm", values="f1")
    if "center" not in w or w["std_clip"].isna().any():
        return None
    committed = d.drop_duplicates("concept").committed_f1.mean()
    return dict(key="boltz", name="Structure-model probes", detail="per-residue Top-$k$ code, layer 47; $F_1$, 3 concepts, 3 SAEs",
                cite="jedryszek2026boltz", rows="residue, Top-$k$ code, 2{,}048 latents", readout="logistic", metric="$F_1$",
                unit="layer 47; 3 concepts, 3 SAEs", published=float(committed), rerun=float(w["std"].mean()),
                clip=stat(w["std_clip"] - w["std"]), center=stat((w["center"] - w["std"]).dropna()), pred=prediction("B1", "a"))


def row_itfm():
    p = O / "audit7_itfm" / "per_split.csv"
    if not p.exists():
        return None
    w = pd.read_csv(p)
    w = w[w.representation == "sae"].pivot_table(index="split", columns="arm", values="mean_auroc")
    return dict(key="itfm", name="Gene-level concept probes", detail="gene means of $L_1$ latents; AUROC, 5 splits",
                cite="hu2026interpretfm", rows="gene, mean of $L_1$ latents over tokens, 9{,}216 latents", readout="logistic",
                metric="AUROC", unit="5 splits", published=0.620, rerun=float(w["standardize"].mean()),
                clip=stat(w["standardize_clip"] - w["standardize"]), center=stat(w["center"] - w["standardize"]),
                pred=prediction("B2", "a"))


def row_saffron():
    p = O / "audit7_saffron" / "results.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    ridge = [m for m in d.model.unique() if "ridge" in m.lower()][0]
    w = d[d.model == ridge].pivot(index="seed", columns="arm", values="r2")
    return dict(key="saffron", name="Spatial read-out", detail="per-spot Batch Top-$k$ code; $R^2$, 10 seeds",
                cite="handa2026spatial", rows="spot, Batch Top-$k$ code, 256 latents", readout="ridge", metric="$R^2$",
                unit="10 seeds", published=None, rerun=float(w["all_rows"].mean()),
                clip=stat(w["fold_clip"] - w["all_rows"]), center=stat(w["center"] - w["all_rows"]), pred=prediction("B3", "a"))


def rows() -> list[dict]:
    out = [row_boltz(), row_enz(), row_itfm(),
           row_np(18, 320, "Neuropeptide classifier, $L_1$ code", "$L_1$"),
           row_np(60, 540, "Neuropeptide classifier, Top-$k$ code", "Top-$k$"),
           row_lown(), row_saffron()]
    out = [r for r in out if r is not None]
    return sorted(out, key=lambda r: -r["clip"][0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", type=Path, default=O)
    args = ap.parse_args()
    R = rows()
    lines = ["pipeline | published | re-run with the published scaling | clipping: mean (min to max) | "
             "centring: mean (min to max) | prediction for clipping"]
    for r in R:
        pub = "none" if r["published"] is None else f"{r['published']:.4f}"
        lines.append(f"{r['name']} [{r['detail']}] | {pub} | {r['rerun']:.4f} | "
                     f"{r['clip'][0]:+.4f} ({r['clip'][1]:+.4f} to {r['clip'][2]:+.4f}) | "
                     f"{r['center'][0]:+.4f} ({r['center'][1]:+.4f} to {r['center'][2]:+.4f}) | {r['pred'] or 'none written'}")
    (O / "figure_pipelines_numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    n = len(R)
    height = 0.32 * n + 0.95
    fig, ax = plt.subplots(figsize=(6.9, height))
    fig.subplots_adjust(left=0.415, right=0.885, top=1 - 0.42 / height, bottom=0.42 / height)
    style(ax)
    ax.grid(axis="y", visible=False)
    ys = np.arange(n)[::-1]
    for y, r in zip(ys, R):
        for key, col, mk, dy in (("clip", ORANGE, "o", 0.13), ("center", BLUE, "s", -0.13)):
            m, lo, hi = r[key]
            ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.0, alpha=0.75, zorder=2, solid_capstyle="round")
            ax.scatter([m], [y + dy], s=20, color=col, marker=mk, zorder=3, linewidths=0)
        ax.text(-0.02, y + 0.19, r["name"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                color=INK)
        ax.text(-0.02, y - 0.20, r["detail"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                color=INK2)
        ax.text(1.03, y, r["pred"] or "none", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5,
                color=INK if r["pred"] else MUTED)
    ax.text(1.03, n - 0.45, "prediction for\nclipping", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=7, color=INK2)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, n - 0.4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("change of the pipeline's own metric relative to its published scaling", fontsize=8, color=INK2)
    ax.scatter([], [], s=20, color=ORANGE, marker="o", label="standardized, held-out values clipped")
    ax.scatter([], [], s=20, color=BLUE, marker="s", label="centred only")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.5, frameon=False, handletextpad=0.2,
              columnspacing=1.4, borderpad=0.2, labelcolor=INK)
    out = args.fig_dir / "figure_pipelines_v21.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
