#!/usr/bin/env python3
"""LaTeX tables of the wider audit of published pipelines and of the re-run that follows it
(outputs/audit_round6_protocol.md, outputs/audit_round6_rerun_plan.md), written to
<paper_dir>/SI/tables. Every value written is printed.

Usage: python make_tables_round6.py <paper_dir>
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

from make_tables_round3 import write
from summarize_audit6 import comparison, enzyme_mean_rows, hu, summary

O = Path(__file__).resolve().parent / "outputs"


def sg(x: float, nd: int = 2) -> str:
    """Signed value with `nd` decimals; a value that rounds to zero is written without a sign."""
    return f"{0:.{nd}f}" if abs(x) < 0.5 * 10 ** -nd else f"{x:+.{nd}f}"


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def table_audit_wide(paper):
    """Pipelines of the frame whose read-out code was read."""
    rows = [r for r in csv.DictReader(open(O / "audit_round6_records.csv")) if r["class"] == "inspected"]
    order = {"standardization": 0, "maximum absolute value": 1, "none; min-max in one path": 2, "fixed rescaling": 3, "none": 4}
    rows.sort(key=lambda r: (r["stratum"] != "protein or nucleic acid", order[r["scaling"]],
                             r["rows"].startswith("pooled"), r["short_name"]))
    lines, prev = [], None
    for r in rows:
        if prev is not None and r["stratum"] != prev:
            lines.append("\\addlinespace")
        prev = r["stratum"]
        repo = r["repository"]
        repo = (r"{\scriptsize\texttt{" + tex(repo.replace("@", " @")) + "}}") if "/" in repo else tex(repo)
        cells = [tex(r["short_name"]) + r"\newline{\scriptsize\texttt{" + tex(r["identifier"]) + "}}", repo, tex(r["readout"]),
                 tex(r["rows"]), tex(r["scaling"])]
        print("audit_wide", cells)
        lines.append(" & ".join(cells) + " \\\\")
    n_p = sum(r["stratum"] == "protein or nucleic acid" for r in rows)
    write(paper, "audit_wide",
          "Scaling of SAE latents before a supervised read-out in the works that cite one of the "
          "three SAE releases and whose read-out code is public.",
          "tab:audit_wide", "p{4.3cm}p{8.0cm}p{3.0cm}p{3.3cm}p{3.2cm}",
          r"Work and identifier & Repository (commit) & Read-out & Rows of the read-out & Scaling of the latents \\",
          lines,
          f"The first {n_p} rows are protein and nucleic-acid models; the others are single-cell, "
          "spatial-transcriptomic and chemical models. Standardization: each latent is centred and "
          "divided by its standard deviation. In the SAFFRON code, and for one of the three inputs of "
          "the enzyme-function code, the statistics are those of all rows, computed before the split; "
          "in the others they are those of the fitting rows. None of the pipelines that standardize "
          "bounds held-out values. The VFUSE repository was identified from the SAE configuration "
          "and is not linked from the paper. File and lines of each "
          "read-out are in \\texttt{analysis/outputs/audit\\_round6\\_records.csv} of the code archive.")


def table_np_rerun(paper):
    """Re-run of the published neuropeptide classifiers with the scaling varied."""
    p18, p60 = O / "audit6_np" / "probe_results.csv", O / "audit6_np" / "probe_results_l60.csv"
    if not (p18.exists() and p60.exists()):
        return
    lines = []
    for label, p in (("InterPLM $L_1$, layer 18", p18), ("ESMC-6B Top-$k$, block 60", p60)):
        if lines:
            lines.append("\\addlinespace")
        for r in summary(pd.read_csv(p)):
            name = "by fold" if r["N"] == "selected" else f"{int(r['N']):,}".replace(",", "{,}")
            cells = [label, name, hu(r["published"]), hu(r["rerun"]), f"{r['mean_abs_diff_to_published']:.2f}"]
            for arm in ("std_clip", "center", "none"):
                cells.append(f"${sg(r[arm + '_mean'])}$ [${sg(r[arm + '_min'])}$, ${sg(r[arm + '_max'])}$]")
            cells += [f"{r['selected_min_nonzero']:,}".replace(",", "{,}"), f"{r['max_abs_z_test']:.0f}"]
            print("np_rerun", cells)
            lines.append(" & ".join(cells) + " \\\\")
    write(paper, "np_rerun",
          "Re-run of two classifiers of neuropeptide precursors from the repository of a published study, on max-pooled SAE codes "
          "(69{,}098 sequences, ten published folds): test accuracy in percent, mean over the folds.",
          "tab:np_rerun", "llrrrlllrr",
          r"& & \multicolumn{3}{c}{\texttt{StandardScaler} (published)} & \multicolumn{3}{c}{Change in accuracy, points [range over folds]} & & \\" "\n"
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
          r"Code & Latents & Published & Re-run & $|$diff.$|$ & Clipped & Centred & Unscaled & Fewest nonzero & Largest $|z|$ \\",
          lines,
          "Latents: number of top-ranked latents in the model; ``by fold'' is the number with the "
          "highest published validation accuracy of each fold. Published: per-fold results in "
          "the repository of the study; its preprint describes the layer-18 classifier only. The "
          "models of the repository use 320 (layer 18) and 540 (block 60) latents. $|$diff.$|$: mean over folds of the absolute "
          "difference between the published and the re-run test accuracy. Clipped: held-out "
          "standardized values clipped to the fitting range. Fewest nonzero: the smallest number of "
          "fitting sequences (of 58{,}838 to 63{,}608) in which a selected latent is nonzero. Largest "
          "$|z|$: the largest absolute standardized held-out value. Solver, penalty, iterations, seed, "
          "folds and ranking of the latents are those of the published code.")


def table_np_compare(paper):
    """The published comparison of the two classifiers under each scaling."""
    p18, p60 = O / "audit6_np" / "probe_results.csv", O / "audit6_np" / "probe_results_l60.csv"
    if not (p18.exists() and p60.exists()):
        return
    name = {"published": "Published values", "std": "\\texttt{StandardScaler}, re-run", "std_clip": "Clipped",
            "center": "Centred", "none": "Unscaled"}
    lines = []
    for r in comparison(pd.read_csv(p18), pd.read_csv(p60)):
        cells = [name[r["arm"]], hu(r["l18"]), hu(r["l60"]), f"${r['diff']:+.2f}$", f"{r['sd']:.2f}",
                 f"{r['higher']}/10"]
        cells.append("--" if r["arm"] in ("published", "std") else
                     f"${sg(r['change'])}$ [${sg(r['change_min'])}$, ${sg(r['change_max'])}$]; {r['change_lower']}/10")
        print("np_compare", cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "np_compare",
          "The comparison of the two classifiers of Table~\\ref{tab:np_rerun} that the repository "
          "of the study reports, under each scaling: test accuracy in percent of the layer-18 $L_1$-code classifier (320 latents) and "
          "of the block-60 Top-$k$-code classifier (540 latents), and their paired difference over "
          "the ten folds.",
          "tab:np_compare", "lrrrrrl",
          r"Scaling & $L_1$ code & Top-$k$ code & Difference & SD & Top-$k$ higher & Change of the difference \\",
          lines,
          "SD: standard deviation of the paired difference over the folds. Change of the "
          "difference: mean over folds of the difference under this scaling minus the difference "
          "under the published scaling, with its range and the number of folds in which the "
          "difference decreased. Differences are computed before rounding. Published values: "
          "per-fold results of the repository of the study.")


def table_enz_rerun(paper):
    """Re-run of the published enzyme-function classifier with the scaling varied."""
    d = O / "audit6_enz"
    files = [d / "probe_results.csv", d / "probe_results_posthoc.csv", d / "probe_results_combined.csv"]
    if not all(f.exists() for f in files):
        return
    name = {"binary": "Binary, unscaled (published)", "std": "Scaler fitted on training proteins (published)",
            "std_clip": "Clipped", "std_clip_rare": "Clipped, latents below 1\\% only",
            "std_clip_common": "Clipped, latents at or above 1\\% only", "center": "Centred", "none": "Unscaled",
            "comb_all": "Scaler fitted on all proteins (published)", "comb_train": "Scaler fitted on training proteins",
            "comb_train_clip": "Scaler fitted on training proteins, clipped"}
    pub = {"binary": ("78.85", "0.974"), "std": ("83.37", "0.944"), "comb_all": ("85.63", "0.969")}
    rows = {r["arm"]: r for r in enzyme_mean_rows(*[pd.read_csv(f) for f in files])}
    lines = []
    for arm in ("binary", "std", "std_clip", "std_clip_rare", "std_clip_common", "center", "none",
                "comb_all", "comb_train", "comb_train_clip"):
        r = rows[arm]
        if arm in ("std", "comb_all"):
            lines.append("\\addlinespace\n\\multicolumn{9}{l}{\\emph{"
                         + ("Magnitudes of all 16{,}384 latents" if arm == "std" else
                            "Binary input and magnitudes concatenated") + "}} \\\\")
        cells = [("" if arm == "binary" else "\\quad ") + name[arm], *pub.get(arm, ("--", "--")), f"{r['top1_42']:.2f}",
                 f"{r['auroc_42']:.3f}", f"{r['top1']:.2f}", f"{r['auroc']:.3f}"]
        cells += ["--", "--"] if arm in ("binary", "std", "comb_all") else [
            f"${sg(r['d_top1'])}$ [${sg(r['d_top1_min'])}$, ${sg(r['d_top1_max'])}$]",
            "$" + sg(r["d_auroc"], 3) + "$ [$" + sg(r["d_auroc_min"], 3) + "$, $" + sg(r["d_auroc_max"], 3) + "$]"]
        print("enz_rerun", cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "enz_rerun",
          "Re-run of a published classifier of enzyme subclass on mean-pooled codes of the block-60 "
          "ESMC-6B SAE (data set rebuilt from UniProt, 4{,}858 proteins, 164 classes): top-1 accuracy "
          "in percent and macro AUROC on the held-out fifth.",
          "tab:enz_rerun", "lrrrrrrll",
          r"& \multicolumn{2}{c}{Published} & \multicolumn{2}{c}{Published seed} & \multicolumn{2}{c}{Mean of five splits} & \multicolumn{2}{c}{Change against the published scaling [range]} \\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
          r"Input and scaling & Top-1 & AUROC & Top-1 & AUROC & Top-1 & AUROC & Top-1, points & AUROC \\",
          lines,
          "Published: values of the study on its own 4{,}868 proteins; the AUROC values are stored in "
          "its repository and are not in its text. Published seed: a stratified 80/20 split of the "
          "rebuilt data set made with the seed of the published code; the four other splits use "
          "seeds 0 to 3. Change: against the published scaling of the same input, mean and range over "
          "the five splits. Clipped: standardized held-out values clipped to the range of the fitting "
          "values of each latent; in the two restricted rows only for latents that are nonzero in "
          "fewer than 1\\% of the training proteins, or only for the others. The two restricted rows "
          "and the rows of the concatenated input are post hoc. Solver, penalty and iteration limit "
          "are those of the published code.")


def main():
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    (paper / "SI/tables").mkdir(parents=True, exist_ok=True)
    table_audit_wide(paper)
    table_np_rerun(paper)
    table_np_compare(paper)
    table_enz_rerun(paper)


if __name__ == "__main__":
    main()
