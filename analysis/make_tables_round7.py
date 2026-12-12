#!/usr/bin/env python3
"""LaTeX tables of round 7 (outputs/audit_round7_plan.md): the confirmatory runs of the two
re-run classifiers and the re-runs of three further published pipelines, written to
<paper_dir>/SI/tables. Every value written is printed. A table whose inputs are missing is
skipped.

Usage: python make_tables_round7.py <paper_dir>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from make_tables_round3 import write
from make_tables_round6 import sg
from summarize_audit6 import hu
from summarize_audit7 import NP_GRID, corrected_interval, itfm_published, lown_cells, np_means

O = Path(__file__).resolve().parent / "outputs"


def table_np_grid(paper):
    """Both neuropeptide classifiers at further numbers of latents (stage A2)."""
    if np_means(18) is None or np_means(60) is None:
        return
    lines = []
    for layer, label in ((18, "$L_1$ code, layer 18"), (60, "Top-$k$ code, block 60")):
        m, diff, n_folds = np_means(layer)
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{label}}}}} \\\\")
        for n in m.index:
            r = m.loc[n]
            pub = hu(r["published"]) if np.isfinite(r["published"]) else "--"
            new = "" if n in (50, 320, 540, 1000) else "$^{*}$"
            cells = [f"{n:,}".replace(",", "{,}") + new, pub, f"{r['std']:.2f}", f"{r['std_clip']:.2f}", f"{r['center']:.2f}",
                     f"${sg(r['center'] - r['std'])}$ [${sg(diff.loc[n].min())}$, ${sg(diff.loc[n].max())}$]",
                     f"{int((diff.loc[n] > 0).sum())}/{n_folds}"]
            print("np_grid", layer, cells)
            lines.append(" & ".join(cells) + " \\\\")
    write(paper, "np_grid",
          "The two classifiers of Table~\\ref{tab:np_rerun} at further numbers of selected latents $N$: mean test "
          "accuracy in percent over the ten published folds.",
          "tab:np_grid", "rrrrrll",
          r"$N$ & Published & Standardized & Clipped & Centred & Centred $-$ standardized & Centred higher \\",
          lines,
          "$^{*}$ Fitted after the predictions of the confirmatory plan were written; the other rows are the "
          "fits of Table~\\ref{tab:np_rerun}. Published: mean of the per-fold values in the repository of the "
          "study, which go up to $N=1{,}000$. Centred $-$ standardized: mean over folds, with the range over "
          "folds. Centred higher: number of folds in which the centred classifier has the higher accuracy.")


def table_enz_confirm(paper, min_splits: int = 20):
    """The enzyme-subclass classifier on 20 new splits, both poolings (stage A1)."""
    names = {"binary": "Binary input, unscaled", "std": "\\quad Standardized (published)", "std_clip": "\\quad Clipped",
             "center": "\\quad Centred", "none": "\\quad Unscaled",
             "comb_all": "\\quad Scaler fitted on all proteins (published)",
             "comb_train": "\\quad Scaler fitted on training proteins",
             "comb_train_clip": "\\quad Scaler fitted on training proteins, clipped"}
    base = {"std_clip": "std", "center": "std", "none": "std", "comb_train": "comb_all", "comb_train_clip": "comb_all"}
    lines = []
    for pooling, label in (("padded", "Pooling over all token positions, as in the published script"),
                           ("residues", "Pooling over the residues, as in the text of the study")):
        p = O / "audit7_enz" / f"confirm_{pooling}.csv"
        if not p.exists():
            return
        d = pd.read_csv(p)
        full = d.groupby("seed").arm.nunique()
        seeds = full[full == d.arm.nunique()].index
        if len(seeds) < min_splits:
            return
        d = d[d.seed.isin(seeds)]
        t1 = d.pivot(index="seed", columns="arm", values="top1") * 100
        au = d.pivot(index="seed", columns="arm", values="auroc")
        ntr, nte = int(d.n_train.iloc[0]), int(d.n_test.iloc[0])
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{label} ({len(seeds)} splits)}}}} \\\\")
        for arm in [a for a in names if a in t1.columns]:
            if arm == "std":
                lines.append("\\multicolumn{5}{l}{Magnitudes of all 16{,}384 latents} \\\\")
            if arm == "comb_all":
                lines.append("\\multicolumn{5}{l}{Binary input and magnitudes concatenated} \\\\")
            cells = [names[arm], f"{t1[arm].mean():.2f}", f"{au[arm].mean():.3f}"]
            if arm in base:
                for tab, nd in ((t1, 2), (au, 3)):
                    x = (tab[arm] - tab[base[arm]]).to_numpy()
                    m, lo, hi = corrected_interval(x, ntr, nte)
                    cells.append(f"${sg(m, nd)}$ [${sg(lo, nd)}$, ${sg(hi, nd)}$]; {int((x > 0).sum())}/{len(x)}")
            else:
                cells += ["--", "--"]
            print("enz_confirm", pooling, cells)
            lines.append(" & ".join(cells) + " \\\\")
    write(paper, "enz_confirm",
          "The classifier of Table~\\ref{tab:enz_rerun} on 20 further stratified splits of the rebuilt data set (seeds 100 to "
          "119), which were drawn after the predictions of the confirmatory plan had been written: mean top-1 accuracy in "
          "percent and mean macro AUROC.",
          "tab:enz_confirm", "lrrll",
          r"Input and scaling & Top-1 & AUROC & Change in top-1, points & Change in AUROC \\",
          lines,
          "Change: mean over the splits of the paired difference against the published scaling of the same input, with a "
          "95\\% interval from the corrected resampled $t$ statistic (standard error multiplied by "
          "$\\sqrt{1/J+n_\\mathrm{test}/n_\\mathrm{train}}$ with $J=20$; 19 degrees of freedom), and the number of splits in "
          "which the difference is positive. The splits share proteins, so the counts are descriptive.")


def table_boltz(paper):
    """Per-residue probes of the Boltz-1 study on the rebuilt activations (stage B1)."""
    pr, ps = O / "audit7_boltz" / "probe_raw.csv", O / "audit7_boltz" / "probe_sae.csv"
    if not (pr.exists() and ps.exists()):
        return
    raw, sae = pd.read_csv(pr), pd.read_csv(ps)
    if set(raw.layer.unique()) != {20, 47} or set(sae.layer.unique()) != {20, 47} or sae.representation.nunique() < 3:
        return
    sw_rows = raw[raw.concept_set == "swissprot"]
    n_sw, n_sw_committed = int(sw_rows.n_proteins.iloc[0]), int(sw_rows.committed_n_proteins.iloc[0])
    lines = []
    for layer in (20, 47):
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{Layer {layer}}}}} \\\\")
        for cs in ("secondary", "swissprot"):
            r = raw[(raw.layer == layer) & (raw.concept_set == cs)]
            x = sae[(sae.layer == layer) & (sae.concept_set == cs)]
            rp = r.pivot_table(index="concept", columns="arm", values="f1")
            sp = x.pivot_table(index="concept", columns="arm", values="f1")          # mean over the seeds
            s1 = x[x.representation == "sae_seed1"].pivot_table(index="concept", columns="arm", values="f1")
            rc = r.drop_duplicates("concept").set_index("concept").committed_f1
            sc = x.drop_duplicates("concept").set_index("concept").committed_f1
            order = list(dict.fromkeys(r.concept))
            groups = [("Secondary structure: " + c.split(":")[-1], [c]) for c in order] if cs == "secondary" else \
                     [(f"{len(order)} SwissProt concepts, mean", order)]
            for label, cc in groups:
                cells = [label, f"{rc[cc].mean():.3f}", f"{rp.loc[cc, 'std'].mean():.3f}",
                         f"${sg((rp.loc[cc, 'std_clip'] - rp.loc[cc, 'std']).mean(), 4)}$",
                         f"{sc[cc].mean():.3f}", f"{sp.loc[cc, 'std'].mean():.3f}",
                         f"${sg((sp.loc[cc, 'std_clip'] - sp.loc[cc, 'std']).mean(), 4)}$",
                         f"${sg((s1.loc[cc, 'center'] - s1.loc[cc, 'std']).mean(), 3)}$"]
                print("boltz", layer, cells)
                lines.append(" & ".join(cells) + " \\\\")
    write(paper, "boltz",
          "Per-residue probes of the Boltz-1 study on the rebuilt activations: per-domain $F_1$ of a logistic "
          "regression on the raw single representation (384 values) and on the Top-$k$ SAE code (2{,}048 latents, "
          "256 active per residue).",
          "tab:boltz", "lrrlrrll",
          r"Concept & Raw, committed & Raw, re-run & Raw, clipped & SAE, committed & SAE, re-run & SAE, clipped & SAE, centred \\",
          lines,
          "Committed: values in the repository of the study. Re-run: the published scaling, a \\texttt{StandardScaler} "
          "fitted in each fold. Clipped, centred: change against the re-run with the published scaling. The SAE columns "
          "are means over the three SAEs of a layer, except the centred column, which is for the first. The last row of "
          f"each layer is the mean over the SwissProt concepts, on {n_sw} of the {n_sw_committed} proteins of the study.")


def table_itfm(paper):
    """Re-run of the gene-level read-out of interpreTFM and the values of its repository (stage B2)."""
    ps = O / "audit7_itfm" / "summary.csv"
    if not ps.exists():
        return
    s = pd.read_csv(ps).set_index(["representation", "arm"])
    per = pd.read_csv(O / "audit7_itfm" / "per_split.csv").pivot_table(index=["representation", "split"], columns="arm",
                                                                      values="mean_auroc")
    name = {"standardize": "Standardized (published)", "standardize_clip": "Standardized, clipped", "center": "Centred",
            "none": "Unscaled"}
    lines = []
    for rep, label in (("hidden", "Hidden state (1,152 columns)"), ("sae", "SAE latents (9,216 columns)")):
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{label}}}}} \\\\")
        for arm in ("standardize", "standardize_clip", "center", "none"):
            x = s.loc[(rep, arm)]
            d = per.loc[rep][arm] - per.loc[rep]["standardize"]
            cells = [name[arm], f"{x.published:.3f}" if np.isfinite(x.published) else "--", f"{x['mean']:.3f}", f"{x['std']:.3f}",
                     "--" if arm == "standardize" else f"${sg(d.mean(), 3)}$ [${sg(d.min(), 3)}$, ${sg(d.max(), 3)}$]"]
            print("itfm", rep, cells)
            lines.append(" & ".join(cells) + " \\\\")
    write(paper, "itfm",
          "Re-run of the gene-level read-out of interpreTFM on one layer (CosMx lung section, layer 2 of "
          "Geneformer): mean test AUROC over the concepts of a split, averaged over five splits of the genes.",
          "tab:itfm", "lrrrl",
          r"Scaling & Published & Re-run & SD & Change from the published scaling \\",
          lines,
          "Published: Supplementary Table S3 of the study as pinned in its repository. SD: standard deviation "
          "over the five splits. Change: mean over splits of the paired difference, with its range. Clipped: "
          "the standardized held-out values are clipped to the range of the fitting genes and the fitted model "
          "is unchanged.")
    lines = []
    for r in itfm_published():
        cells = [r["layer"], f"{r['raw_std']:.3f}", f"{r['raw_center']:.3f}", f"{r['sae_std']:.3f}", f"{r['sae_center']:.3f}",
                 f"${sg(r['sae_gain'], 3)}$", f"${sg(r['gap_std'], 3)}$", f"${sg(r['gap_center'], 3)}$"]
        print("itfm_published", cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "itfm_published",
          "Values of the interpreTFM repository for the gene-level read-out of six layers: mean test AUROC of the probe on "
          "the raw hidden state and on the SAE latents, with per-feature standardization and with centring only.",
          "tab:itfm_published", "lrrrrrrr",
          r"Data set and layer & Raw, std. & Raw, centred & SAE, std. & SAE, centred & SAE: centred $-$ std. & "
          r"Raw $-$ SAE, std. & Raw $-$ SAE, centred \\",
          lines,
          "Source: \\path{tests/reproduction/expected.py}, lines 76 to 93, of \\texttt{maiziezhoulab/interpreTFM} "
          "at commit \\texttt{cbfd673}, which pins Supplementary Table S3 of the study. These are results of that "
          "study; the differences in the last three columns were computed here from its rounded values.")


def table_saffron(paper):
    """Cross-validated read-out of SAFFRON features under five arrangements of the scaler (stage B3)."""
    p = O / "audit7_saffron" / "results.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    ridge = [m for m in d.model.unique() if "ridge" in m.lower()][0]
    name = {"all_rows": "Scaler fitted on all rows (published)", "fold": "Scaler fitted on the fitting rows",
            "fold_clip": "Fitting rows, held-out values clipped", "center": "Centred", "none": "Unscaled"}
    lines = []
    for arm in ("all_rows", "fold", "fold_clip", "center", "none"):
        cells = [name[arm]]
        for mdl in ("omp_2", "omp_20", ridge):
            x = d[(d.model == mdl) & (d.arm == arm)].set_index("seed").r2
            cells.append(f"{x[0]:.4f}; {x.mean():.4f} [{x.min():.4f}, {x.max():.4f}]")
        print("saffron", cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "saffron",
          "Read-out of the SAFFRON features of the colorectal tutorial data set (2,054 spots, 256 latents) under "
          "five arrangements of the scaling: five-fold cross-validated $R^2$.",
          "tab:saffron", "llll",
          r"Scaling & OMP, 2 latents & OMP, 20 latents & Ridge \\",
          lines,
          "Each cell gives the value with the folds of seed 0, then the mean over ten seeds of the folds with its "
          "range. OMP: orthogonal matching pursuit with a fixed number of latents; ridge: penalty selected by "
          "the internal cross-validation of \\texttt{RidgeCV}.")


def table_lown_clip(paper):
    """Low-N fitness probes with every column clipped (outputs/audit_round7_lown_note.md)."""
    p = O / "audit7_lown" / "results.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    c = lown_cells(d)
    out = d[d.conv == "standard"].pivot_table(index=["dataset", "train_size"], columns="model", values="share_test_outside")
    if len(c) != 30 or d.groupby(["dataset", "train_size", "model", "conv"]).size().nunique() != 1:
        raise SystemExit("low-N: the run with every column clipped is not complete")

    def cells(label, x, o):
        m = x.mean()
        v = [label] + [f"{m[(mdl, arm)]:.3f}" for mdl in ("ft", "sae") for arm in ("standard", "clip_all")]
        v += [f"${sg(m[('sae', arm)] - m[('ft', arm)], 3)}$" for arm in ("standard", "clip_all")]
        v += [f"{100 * o['ft'].mean():.1f}", f"{100 * o['sae'].mean():.1f}"]
        print("lown_clip", v)
        return " & ".join(v) + " \\\\"

    lines = [cells(str(n), c.xs(n, level="train_size"), out.xs(n, level="train_size"))
             for n in sorted(c.index.get_level_values("train_size").unique())]
    lines += ["\\midrule", cells("All cells", c, out)]
    write(paper, "lown_clip",
          "Low-$N$ fitness probes of \\citet{tsui2025lowN} with the standardized validation and test values of every "
          "column clipped to the training range: mean test Spearman correlation over six assays and nine runs.",
          "tab:lown_clip", "lrrrrrrrr",
          r"\multicolumn{1}{l}{} & \multicolumn{2}{c}{Dense probe} & \multicolumn{2}{c}{SAE probe} & "
          r"\multicolumn{2}{c}{Lead of the SAE probe} & \multicolumn{2}{c}{Outside range (\%)} \\" "\n"
          r"Training size & publ. & clipped & publ. & clipped & publ. & clipped & dense & SAE \\",
          lines,
          "Dense probe: ridge regression on the mean-pooled embedding of the fine-tuned ESM-2; SAE probe: on the "
          "mean-pooled Top-$k$ code. publ.: \\texttt{StandardScaler} as published. Outside range: share of the "
          "standardized test values that lie outside the range of the training rows. The training size includes "
          "the tenth of the rows used to choose the penalty.")


def table_pipelines(paper):
    """One row per re-run pipeline: the values that Figure 5 of the main text plots."""
    from make_fig_pipelines import rows
    lines = []
    for r in rows():
        ch = lambda t: f"${sg(t[0], 3)}$ [${sg(t[1], 3)}$, ${sg(t[2], 3)}$]"
        cells = ["\\citet{" + r["cite"] + "}", r["rows"] + "; " + r["readout"], f"{r['metric']}, {r['unit']}",
                 "--" if r["published"] is None else f"{r['published']:.3f}", f"{r['rerun']:.3f}", ch(r["clip"]), ch(r["center"]),
                 r["pred"] or "none written"]
        print("pipelines", cells)
        lines.append(" & ".join(cells) + " \\\\")
    write(paper, "pipelines",
          "Published pipelines that standardize SAE latents and were re-run: the pipeline's own metric with the "
          "published scaling, and its change when the standardized held-out values are clipped to the fitting range "
          "and when the latents are centred only. Rows are ordered by the change under clipping.",
          "tab:pipelines", "p{2.6cm}p{4.6cm}p{2.6cm}rrllp{1.5cm}",
          r"Study & Rows, code and read-out & Metric and units & Published & Re-run & Clipped & Centred & Prediction for clipping \\",
          lines,
          "All metrics are on a scale from 0 to 1, so that a change of $0.010$ in an accuracy is one percentage point. "
          "Re-run: mean over the units with the published scaling. Clipped, Centred: mean change over the units, with its "
          "range. Published: the value of the study for the same quantity where it gives one. Prediction for clipping: "
          "outcome of the prediction written before the run (Table~\\ref{tab:audit_predictions}). For the "
          "structure-model probes the centred value is that of the first of the three SAEs. For the spatial read-out the "
          "published scaler is fitted on all spots, and the clipped arrangement fits it in each fold and clips. For the "
          "low-$N$ probes every column is clipped; that arm and its prediction were added on 12 December 2026, after the "
          "result with clipping of the rare columns only was known (Section~\\ref{app:audit_cited}). The prediction "
          "concerned the lead of the SAE probe over the dense probe, which fell from $0.023$ to $0.019$; the dense probe "
          "rose by $0.018$. The note with that prediction would count the pipeline as unchanged, and the text reports it "
          "apart from the pipelines with a rise of the SAE read-out alone and from those without a change. These values are "
          "plotted in Fig.~5 of the main text.")


ARM_WORDS = (("comb_train_clip", "concatenated input with the scaler of the training proteins, clipped"),
             ("comb_train", "concatenated input with the scaler of the training proteins"),
             ("comb_all", "concatenated input as published"), ("standardize_clip", "clipped"), ("std_clip", "clipped"),
             ("standardize", "standardized"), ("std", "standardized"), ("center", "centred"), ("none", "unscaled"))


def thousands(t: str) -> str:
    t = t.replace(",", "")
    head, _, tail = t.partition(".")
    sign = head[0] if head[0] in "+-" else ""
    head = f"{int(head.lstrip('+-')):,}".replace(",", "{,}")
    return sign + head + ("." + tail if tail else "")


def words(s: str) -> str:
    """An outcome string of summarize_audit7.py in the words and notation of the manuscript."""
    for a, b in ARM_WORDS:
        s = re.sub(rf"\b{a}\b", b, s)
    s = s.replace("%", "\\%").replace("L1", "$L_1$").replace("Top-k", "Top-$k$").replace("R2", "$R^2$")
    s = re.sub(r"\bN = (\d[\d,]*)", lambda m: "$N=" + thousands(m.group(1)) + "$", s)
    parts = s.split("$")                       # numbers outside mathematics are set as mathematics
    num = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")
    for k in range(0, len(parts), 2):
        parts[k] = num.sub(lambda m: "$" + thousands(m.group(0)) + "$", parts[k])
    return "$".join(parts)


# Statement and rule of each prediction of audit_round7_plan.md in the words of the manuscript.
ROUND7 = {
    ("A1", "a"): "Clipping raises the top-1 accuracy of the standardized magnitudes by at least 0.5 points on average, in at least 16 of 20 splits",
    ("A1", "b"): "In macro AUROC the binary input is above the standardized magnitudes in at least 16 of 20 splits, and the clipped magnitudes are above the binary input in at least 16 of 20",
    ("A1", "c"): "The concatenated input leads the magnitudes by at least 0.5 points when scaled as published, and by 0.3 points or less in absolute value when its scaler is fitted on the training proteins",
    ("A1", "d"): "In top-1 accuracy the magnitudes are above the binary input in 20 of 20 splits under each of four scalings",
    ("A1", "e"): "With pooling over residues: clipping raises the top-1 accuracy by at least 1.0 point; the binary input is above the standardized magnitudes in AUROC in at least 16 of 20 splits; the clipped magnitudes are within 0.003 of the binary input",
    ("A2", "a"): "The published curve of the L1 classifier is reproduced: within 0.5 points at five further $N$, and at least 1.0 point lower at $N=800$ than at 320",
    ("A2", "b"): "Under centring the L1 classifier is not more than 0.5 points below its value at $N=320$ at any $N$ from 450 to 2,000",
    ("A2", "c"): "The gain from centring grows with $N$ (L1 classifier): larger at 800 than at 450, larger at 2,000 than at 800, at most one decrease between neighbouring $N$",
    ("A2", "d"): "The Top-k classifier changes by 0.3 points or less under centring at each new $N$, and declines by at least 0.5 points from $N=540$ to 1,000 under both scalings",
    ("B1", "a"): "Clipping changes the $F_1$ of the SAE probe by less than 0.005 for helix, strand and coil at both layers",
    ("B1", "b"): "Clipping changes the mean $F_1$ of the SAE probe over the 12 SwissProt concepts by less than 0.01 at both layers",
    ("B1", "c"): "The mean difference between the raw probe and the SAE probe over the 12 SwissProt concepts changes by less than 0.01 when both are clipped",
    ("B2", "a"): "Clipping recovers at least half of the gain of the SAE probe from centring",
    ("B2", "b"): "Clipping changes the probe on the raw hidden state by less than 0.01",
    ("B3", "a"): "For the ridge read-out, fitting the scaler in each fold changes the cross-validated R2 by less than 0.02, and clipping changes it by less than 0.02",
    ("B5", "a"): "Clipping every column changes the mean lead of the SAE probe over the dense probe by less than 0.01 (low confidence)",
}
HEADS = {"A1": "Enzyme-subclass classifier, 20 new splits (Section~\\ref{app:enz_rerun})",
         "A2": "Neuropeptide classifiers, further numbers of latents (Section~\\ref{app:np_rerun})",
         "B1": "Per-residue probes of a structure model (Section~\\ref{app:boltz_rerun})",
         "B2": "Gene-level concept probes (Section~\\ref{app:itfm_rerun})",
         "B3": "Spatial read-out (Section~\\ref{app:saffron_rerun})",
         "B5": "Low-$N$ fitness probes, every column clipped; note of 12 December 2026 (Section~\\ref{app:audit_cited})"}


def round6_predictions() -> list[tuple[str, str, str]]:
    """The seven predictions of the first audit stage, with outcomes computed from its result files."""
    d18 = pd.read_csv(O / "audit6_np" / "probe_results.csv")
    w = d18[d18.n_features == 320].pivot_table(index="fold", columns="arm", values="test_accuracy")
    e = pd.read_csv(O / "audit6_enz" / "probe_results.csv")
    e = e[e.pooling == "padded"]
    c = pd.read_csv(O / "audit6_enz" / "probe_results_combined.csv")
    t = pd.concat([e, c]).pivot_table(index="seed", columns="arm", values="top1") * 100
    share = 100 * e.rare_lt1pct.mean() / 16384
    clip42 = t.loc[42, "std_clip"] - t.loc[42, "std"]
    lead = (t["comb_all"] - t["std_clip"]).mean()
    c42 = t.loc[42, "comb_train_clip"] - t.loc[42, "comb_all"]
    yes = lambda ok: "yes" if ok else "no"
    return [
        ("Neuropeptide $L_1$ classifier: clipping changes the mean test accuracy at 320 latents by less than 0.1 points",
         f"${sg((w['std_clip'] - w['std']).mean(), 3)}$ points", yes(abs((w["std_clip"] - w["std"]).mean()) < 0.1)),
        ("Enzyme classifier: at least 30\\% of the pooled latents are nonzero in fewer than 1\\% of the training proteins",
         f"${share:.1f}\\%$", yes(share >= 30)),
        ("Enzyme classifier: clipping raises the top-1 accuracy with the published seed by at least 0.5 points (low confidence)",
         f"${sg(clip42)}$ points", yes(clip42 >= 0.5)),
        ("Concatenated input scaled as published: top-1 accuracy within 2 points of the published 85.63 percent with the published seed",
         f"${t.loc[42, 'comb_all']:.2f}$ percent", yes(abs(t.loc[42, "comb_all"] - 85.63) <= 2)),
        ("Concatenated input: a scaler fitted on the training proteins gives a lower top-1 accuracy with the published seed (low confidence)",
         f"${t.loc[42, 'comb_train']:.2f}$ percent", yes(t.loc[42, "comb_train"] < t.loc[42, "comb_all"])),
        ("Concatenated input: with that scaler and clipping, within 0.5 points of the published arrangement with the published seed",
         f"${sg(c42)}$ points", yes(abs(c42) <= 0.5)),
        ("Lead of the concatenated input as published over the clipped magnitudes below 1 point on average over five splits (low confidence)",
         f"${sg(lead)}$ points", yes(lead < 1)),
    ]


def table_audit_predictions(paper):
    """Every prediction of the two audit stages with its outcome, as a longtable."""
    rows = [f"\\multicolumn{{3}}{{l}}{{\\emph{{First stage: notes written before the re-runs of two classifiers "
            f"(Sections~\\ref{{app:np_rerun}} and~\\ref{{app:enz_rerun}})}}}} \\\\"]
    n_yes = n_no = 0
    for statement, outcome, held in round6_predictions():
        cells = [statement, outcome, held]
        print("audit_predictions", cells)
        rows.append(" & ".join(cells) + " \\\\")
        n_yes, n_no = n_yes + (held == "yes"), n_no + (held == "no")
    pp = O / "audit7_predictions.csv"
    if pp.exists():
        d = pd.read_csv(pp)
        for stage in ("A2", "A1", "B1", "B2", "B3", "B5"):
            x = d[d.stage == stage]
            if x.empty:
                continue
            rows += ["\\addlinespace", f"\\multicolumn{{3}}{{l}}{{\\emph{{Second stage. {HEADS[stage]}}}}} \\\\"]
            for r in x.itertuples():
                # Arm names are replaced before the first letter is capitalized; a capital would hide the name.
                seen = words(r.observed)
                assert not re.search(r"[a-z]_[a-z]", seen), f"arm name left in an outcome: {seen}"
                cells = [words(ROUND7[(stage, r.prediction)]), seen[0].upper() + seen[1:], r.holds]
                print("audit_predictions", cells)
                rows.append(" & ".join(cells) + " \\\\")
                n_yes, n_no = n_yes + (r.holds == "yes"), n_no + (r.holds == "no")
    print(f"audit_predictions: {n_yes} held, {n_no} failed, {n_yes + n_no} in all")
    head = "Prediction & Outcome & Held \\\\"
    tex = ("{\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{p{0.47\\linewidth}p{0.40\\linewidth}p{0.07\\linewidth}}\n"
           "\\caption{Every prediction of the two audit stages, with its outcome. The first stage is described in "
           "three dated notes and the second in a dated plan and one later note, which Sections~\\ref{app:audit_cited}, "
           "\\ref{app:np_rerun} and~\\ref{app:enz_rerun} name; each file is dated before the fits that it concerns. "
           "Accuracies are in percentage points.}\n"
           "\\label{tab:audit_predictions} \\\\\n\\toprule\n" + head + "\n\\midrule\n\\endfirsthead\n\\toprule\n" + head +
           "\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n" + "\n".join(rows) + "\n\\end{longtable}}\n")
    (paper / "SI/tables/audit_predictions.tex").write_text(tex)
    print(f"wrote SI/tables/audit_predictions.tex ({len(rows)} rows)")


def main():
    paper = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "tables"
    (paper / "SI/tables").mkdir(parents=True, exist_ok=True)
    table_pipelines(paper)
    table_np_grid(paper)
    table_enz_confirm(paper)
    table_boltz(paper)
    table_itfm(paper)
    table_saffron(paper)
    table_lown_clip(paper)
    table_audit_predictions(paper)


if __name__ == "__main__":
    main()
