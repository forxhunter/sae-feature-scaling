"""Decides the predictions of outputs/audit_round7_plan.md from the stored results.

Each prediction is decided with the rule written in that file before the runs. A stage whose
result files are missing is skipped and named in the output.

Input:  outputs/audit7_enz/confirm_{padded,residues}.csv            (A1, audit7_enz_confirm.py)
        outputs/audit7_np/grid_results_l{18,60}.csv, grid_tight_l18.csv (A2, audit7_np_grid.py)
        outputs/audit6_np/probe_results.csv, probe_results_l60.csv  (stored N of round 6)
        outputs/audit7_boltz/probe_{raw,sae,control}.csv, folds_*.csv, labels/label_counts.csv (B1)
        outputs/audit7_itfm/summary.csv, per_split.csv, folds.csv, control.csv (B2)
        outputs/audit7_saffron/results.csv                          (B3)
Output: outputs/audit7_numbers.txt, outputs/audit7_predictions.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent / "outputs"
NP_NEW = (100, 200, 450, 650, 800, 1500, 2000)
NP_GRID = (100, 200, 320, 450, 650, 800, 1000, 1500, 2000)


def corrected_interval(d: np.ndarray, n_train: int, n_test: int) -> tuple[float, float, float]:
    """Mean and 95% interval of a difference over J resampled splits (Nadeau and Bengio)."""
    J = len(d)
    se = d.std(ddof=1) * np.sqrt(1 / J + n_test / n_train)
    h = stats.t.ppf(0.975, J - 1) * se
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def pred(stage, pid, statement, criterion, observed, holds) -> dict:
    return dict(stage=stage, prediction=pid, statement=statement, criterion=criterion, observed=observed,
                holds="yes" if holds else "no")


# ----------------------------------------------------------------------------- A1
def a1():
    pp, pr = OUT / "audit7_enz" / "confirm_padded.csv", OUT / "audit7_enz" / "confirm_residues.csv"
    if not pp.exists() or not pr.exists():
        return ["A1: results not complete"], []
    L, P = ["### A1. Enzyme function, 20 new splits (seeds 100 to 119)"], []
    tabs = {}
    for name, path in (("padded", pp), ("residues", pr)):
        d = pd.read_csv(path)
        n_seed = d.seed.nunique()
        if n_seed < 20 or d.groupby("seed").arm.nunique().min() < d.arm.nunique():
            return [f"A1: {name} pooling has {n_seed} complete splits of 20"], []
        t1 = d.pivot(index="seed", columns="arm", values="top1") * 100
        t5 = d.pivot(index="seed", columns="arm", values="top5") * 100
        au = d.pivot(index="seed", columns="arm", values="auroc")
        tabs[name] = (t1, t5, au, int(d.n_train.iloc[0]), int(d.n_test.iloc[0]))
        L += ["", f"{name} pooling: {n_seed} splits, {int(d.n_train.iloc[0])} fitting and {int(d.n_test.iloc[0])} held-out proteins, "
                  f"{int(d.n_classes.iloc[0])} classes", "arm | top-1 mean (sd) | top-5 mean (sd) | AUROC mean (sd)"]
        for arm in d.arm.unique():
            L.append(f"{arm} | {t1[arm].mean():.2f} ({t1[arm].std(ddof=1):.2f}) | {t5[arm].mean():.2f} ({t5[arm].std(ddof=1):.2f}) | "
                     f"{au[arm].mean():.4f} ({au[arm].std(ddof=1):.4f})")

    def diff(tab, a, b, name, unit, nd):
        t1, _, au, ntr, nte = tabs[name]
        d = (tab[a] - tab[b]).to_numpy()
        m, lo, hi = corrected_interval(d, ntr, nte)
        L.append(f"{name}, {unit}, {a} minus {b}: mean {m:+.{nd}f}, 95% interval {lo:+.{nd}f} to {hi:+.{nd}f}, "
                 f"positive in {int((d > 0).sum())} of {len(d)}, range {d.min():+.{nd}f} to {d.max():+.{nd}f}")
        return m, int((d > 0).sum()), len(d)

    t1, _, au, _, _ = tabs["padded"]
    L += ["", "Differences (corrected resampled t interval, 19 degrees of freedom):"]
    m, k, n = diff(t1, "std_clip", "std", "padded", "top-1 points", 2)
    P.append(pred("A1", "a", "Clipping raises top-1 of the standardized magnitudes (padded)",
                  "mean >= 0.5 and positive in >= 16 of 20", f"mean {m:+.2f}, positive in {k} of {n}", m >= 0.5 and k >= 16))
    _, k1, _ = diff(au, "binary", "std", "padded", "AUROC", 4)
    _, k2, _ = diff(au, "std_clip", "binary", "padded", "AUROC", 4)
    P.append(pred("A1", "b", "The AUROC order of binary and magnitudes depends on clipping (padded)",
                  "binary above std in >= 16 of 20 and std_clip above binary in >= 16 of 20",
                  f"binary above std in {k1} of {n}; std_clip above binary in {k2} of {n}", k1 >= 16 and k2 >= 16))
    m1, _, _ = diff(t1, "comb_all", "std", "padded", "top-1 points", 2)
    m2, _, _ = diff(t1, "comb_train", "std", "padded", "top-1 points", 2)
    diff(t1, "comb_train_clip", "std_clip", "padded", "top-1 points", 2)
    P.append(pred("A1", "c", "The lead of the concatenated input comes with its scaler (padded)",
                  "mean of comb_all minus std >= 0.5 and mean of comb_train minus std within +/-0.3",
                  f"comb_all minus std {m1:+.2f}; comb_train minus std {m2:+.2f}", m1 >= 0.5 and abs(m2) <= 0.3))
    ks = {}
    for arm in ("std", "std_clip", "center", "none"):
        _, ks[arm], _ = diff(t1, arm, "binary", "padded", "top-1 points", 2)
    P.append(pred("A1", "d", "The top-1 order of the published text does not depend on the scaling (padded)",
                  "std, std_clip, center and none each above binary in 20 of 20",
                  "; ".join(f"{a} above binary in {k} of {n}" for a, k in ks.items()), all(k == 20 for k in ks.values())))
    t1r, _, aur, _, _ = tabs["residues"]
    m, _, _ = diff(t1r, "std_clip", "std", "residues", "top-1 points", 2)
    _, k1, _ = diff(aur, "binary", "std", "residues", "AUROC", 4)
    m3, _, _ = diff(aur, "std_clip", "binary", "residues", "AUROC", 4)
    diff(t1r, "center", "std", "residues", "top-1 points", 2)
    P.append(pred("A1", "e", "Residue pooling",
                  "mean of std_clip minus std >= 1.0; binary above std in AUROC in >= 16 of 20; mean AUROC of std_clip minus binary within +/-0.003",
                  f"std_clip minus std {m:+.2f}; binary above std in {k1} of {n}; AUROC std_clip minus binary {m3:+.4f}",
                  m >= 1.0 and k1 >= 16 and abs(m3) <= 0.003))
    # Everything below adds lines only; no prediction reads a value computed here.
    L += ["", "Reported without a prediction:"]
    for arm in ("std", "std_clip", "center"):
        diff(t1r, arm, "binary", "residues", "top-1 points", 2)
    diff(aur, "center", "binary", "residues", "AUROC", 4)
    diff(au, "center", "binary", "padded", "AUROC", 4)
    diff(au, "none", "binary", "padded", "AUROC", 4)
    diff(au, "comb_all", "binary", "padded", "AUROC", 4)
    diff(au, "comb_train", "std", "padded", "AUROC", 4)
    for name in ("padded", "residues"):
        t5 = tabs[name][1]
        d5 = (t5["std_clip"] - t5["std"]).to_numpy()
        m5, lo5, hi5 = corrected_interval(d5, tabs[name][3], tabs[name][4])
        L.append(f"{name}, top-5 points, std_clip minus std: mean {m5:+.2f}, 95% interval {lo5:+.2f} to {hi5:+.2f}, "
                 f"positive in {int((d5 > 0).sum())} of {len(d5)}")
        b5 = (t5["std"] - t5["binary"]).to_numpy()
        L.append(f"{name}, top-5 points, std minus binary: mean {b5.mean():+.2f}, positive in {int((b5 > 0).sum())} of {len(b5)}; "
                 f"std_clip minus binary: mean {(t5['std_clip'] - t5['binary']).mean():+.2f}, "
                 f"positive in {int((t5['std_clip'] > t5['binary']).sum())} of {len(b5)}")
        x = pd.read_csv(OUT / "audit7_enz" / f"confirm_{name}.csv")
        g = x[x.arm == "std"]
        L.append(f"{name}: latents nonzero in fewer than 1% of the fitting proteins {int(g.rare_lt1pct.min())} to {int(g.rare_lt1pct.max())} of 16384 "
                 f"({g.rare_lt1pct.min() / 16384:.1%} to {g.rare_lt1pct.max() / 16384:.1%}); nonzero in exactly one fitting protein "
                 f"{int(g.nonzero_once.min())} to {int(g.nonzero_once.max())}; standardized held-out values outside the fitting range "
                 f"{int(g.n_outside.min())} to {int(g.n_outside.max())}; largest standardized held-out value {g.max_abs_z_test.min():.0f} to "
                 f"{g.max_abs_z_test.max():.0f}; fits at the limit of 500 iterations: "
                 + (", ".join(f"{a} {int((x[x.arm == a].n_iter >= 500).sum())}" for a in x.arm.unique()
                              if (x[x.arm == a].n_iter >= 500).any()) or "no fit"))
    return L, P


# ----------------------------------------------------------------------------- A2
def np_means(layer: int):
    """Mean test accuracy of one neuropeptide classifier per number of latents and scaling, the
    per-fold difference centred minus standardized, and the number of folds; None if not run."""
    new = OUT / "audit7_np" / f"grid_results_l{layer}.csv"
    old = OUT / "audit6_np" / ("probe_results.csv" if layer == 18 else "probe_results_l60.csv")
    if not new.exists():
        return None
    d = pd.concat([pd.read_csv(new), pd.read_csv(old)], ignore_index=True)
    d = d[d.n_features.isin(NP_GRID + (50, 540))]
    d = d.drop_duplicates(["fold", "n_features", "arm"])
    folds = d.groupby(["n_features", "arm"]).fold.nunique()
    assert folds.min() == folds.max(), f"layer {layer}: unequal numbers of folds"
    m = d.groupby(["n_features", "arm"]).test_accuracy.mean().unstack()
    m["published"] = d.groupby("n_features").published_test_accuracy.mean()
    w = d.pivot_table(index=["n_features", "fold"], columns="arm", values="test_accuracy")
    return m, (w["center"] - w["std"]).unstack(), int(folds.max())


def np_fold(layer: int, n: int, fold: int):
    """Test accuracy of one fold at one number of latents: published, re-run standardized, centred."""
    p = OUT / "audit7_np" / f"grid_results_l{layer}.csv"
    d = pd.read_csv(p)
    d = d[(d.n_features == n) & (d.fold == fold)].set_index("arm")
    if not {"std", "center"} <= set(d.index):
        return None
    return dict(published=float(d.loc["std", "published_test_accuracy"]), std=float(d.loc["std", "test_accuracy"]),
                center=float(d.loc["center", "test_accuracy"]))


def a2():
    if np_means(18) is None or np_means(60) is None:
        return ["A2: results not complete"], []
    L, P = ["### A2. Neuropeptide classifiers, further numbers of latents"], []
    means = {}
    for layer in (18, 60):
        m, diff, n_folds = np_means(layer)
        means[layer] = m
        L += ["", f"layer {layer}: mean test accuracy over {n_folds} folds (%); N = 50, 320, 1,000"
                  f"{' and 540' if layer == 60 else ''} are the stored fits of round 6",
              "N | published | standardized | standardized, clipped | centred | unscaled | centred minus standardized "
              "(range over folds; folds in which centred is higher)"]
        for n in m.index:
            r = m.loc[n]
            pub = f"{r['published']:.3f}" if np.isfinite(r["published"]) else "not published"
            L.append(f"{n} | {pub} | {r['std']:.3f} | {r['std_clip']:.3f} | {r['center']:.3f} | {r['none']:.3f} | "
                     f"{r['center'] - r['std']:+.3f} ({diff.loc[n].min():+.2f} to {diff.loc[n].max():+.2f}; "
                     f"{int((diff.loc[n] > 0).sum())} of {n_folds})")
        L.append(f"layer {layer}: standardized, clipped minus standardized, largest absolute mean difference over N: "
                 f"{(m['std_clip'] - m['std']).abs().max():.3f}")
        L.append(f"layer {layer}: median over folds of centred minus standardized: "
                 + "; ".join(f"N = {n}: {diff.loc[n].median():+.2f}" for n in m.index))
        n_big = diff.max(axis=1).idxmax()
        f_big = diff.loc[n_big].idxmax()
        L.append(f"layer {layer}: largest difference in one fold: {diff.loc[n_big, f_big]:+.2f} at N = {n_big}, fold {f_big}; "
                 f"mean over the other folds at that N: {(diff.loc[n_big].sum() - diff.loc[n_big, f_big]) / (n_folds - 1):+.2f}")
        one = np_fold(layer, n_big, f_big)
        if one is not None:
            pub = f"{one['published']:.2f}" if np.isfinite(one["published"]) else "not published"
            L.append(f"layer {layer}: that fold: published {pub}; re-run standardized {one['std']:.2f}; "
                     f"centred {one['center']:.2f}")
        L.append(f"layer {layer}: standardized mean at N = 320 minus N = 1,500 and 2,000: "
                 f"{m.loc[320, 'std'] - m.loc[1500, 'std']:.2f}, {m.loc[320, 'std'] - m.loc[2000, 'std']:.2f}; "
                 f"centred: {m.loc[320, 'center'] - m.loc[1500, 'center']:.2f}, {m.loc[320, 'center'] - m.loc[2000, 'center']:.2f}")
        for arm, label in (("std", "standardized"), ("center", "centred")):
            L.append(f"layer {layer}: highest mean accuracy, {label}: {m[arm].max():.3f} at N = {int(m[arm].idxmax())}")
    m = means[18]
    dev = {n: m.loc[n, "std"] - m.loc[n, "published"] for n in (100, 200, 450, 650, 800)}
    drop = m.loc[320, "std"] - m.loc[800, "std"]
    P.append(pred("A2", "a", "The published curve of the L1 classifier (layer 18) is reproduced",
                  "standardized mean within 0.5 of the published mean at N = 100, 200, 450, 650, 800; value at 800 at least 1.0 below the value at 320",
                  f"largest deviation {max(abs(v) for v in dev.values()):.3f}; value at 800 is {drop:.2f} below the value at 320",
                  all(abs(v) <= 0.5 for v in dev.values()) and drop >= 1.0))
    below = {n: m.loc[320, "center"] - m.loc[n, "center"] for n in (450, 650, 800, 1500, 2000)}
    P.append(pred("A2", "b", "Under centring the L1 classifier does not decline after N = 320",
                  "centred mean at N = 450, 650, 800, 1,500, 2,000 not more than 0.5 below the centred mean at 320",
                  "centred mean minus the centred mean at N = 320: " + "; ".join(f"N = {n}: {-v:+.2f}" for n, v in below.items()),
                  all(v <= 0.5 for v in below.values())))
    gain = [m.loc[n, "center"] - m.loc[n, "std"] for n in NP_GRID]
    g = dict(zip(NP_GRID, gain))
    decreases = [(a, b) for a, b in zip(NP_GRID[:-1], NP_GRID[1:]) if g[b] < g[a]]
    P.append(pred("A2", "c", "The gain from centring grows with N (layer 18)",
                  "larger at 800 than at 450, larger at 2,000 than at 800, at most one decrease between neighbours of the grid",
                  f"450: {g[450]:+.2f}; 800: {g[800]:+.2f}; 2,000: {g[2000]:+.2f}; decreases between neighbours: {len(decreases)} "
                  f"({', '.join(f'{a} to {b}: {g[b] - g[a]:+.3f}' for a, b in decreases) or 'none'})",
                  g[800] > g[450] and g[2000] > g[800] and len(decreases) <= 1))
    m = means[60]
    gap = {n: m.loc[n, "center"] - m.loc[n, "std"] for n in NP_NEW}
    d_std, d_cen = m.loc[540, "std"] - m.loc[1000, "std"], m.loc[540, "center"] - m.loc[1000, "center"]
    P.append(pred("A2", "d", "The Top-k classifier (layer 60) is not sensitive to the scaling",
                  "absolute value of centred minus standardized at most 0.3 at each new N; accuracy at 1,000 at least 0.5 below 540 under both scalings",
                  f"largest absolute difference {max(abs(v) for v in gap.values()):.3f} (N = {max(gap, key=lambda n: abs(gap[n]))}); "
                  f"decline from 540 to 1,000: standardized {d_std:.2f}, centred {d_cen:.2f}",
                  all(abs(v) <= 0.3 for v in gap.values()) and d_std >= 0.5 and d_cen >= 0.5))
    pt = OUT / "audit7_np" / "grid_tight_l18.csv"
    if pt.exists():
        t = pd.read_csv(pt).groupby(["n_features", "arm"]).agg(acc=("test_accuracy", "mean"), it=("n_iter", "max")).unstack()
        L += ["", "layer 18, tolerance 1e-8 and at most 50,000 iterations (sensitivity analysis):",
              "N | standardized | centred | centred minus standardized | largest number of iterations"]
        for n in t.index:
            L.append(f"{n} | {t.loc[n, ('acc', 'std')]:.3f} | {t.loc[n, ('acc', 'center')]:.3f} | "
                     f"{t.loc[n, ('acc', 'center')] - t.loc[n, ('acc', 'std')]:+.3f} | {int(t.loc[n, 'it'].max())}")
    return L, P


# ----------------------------------------------------------------------------- B1
def boltz_extraction(raw: pd.DataFrame) -> list[str]:
    """Coverage of the activation extraction. extraction.csv holds the last attempt of each protein; it
    is rebuilt from the log of the extraction when that log is present (it is not in the release)."""
    d = OUT / "audit7_boltz"
    if (d / "act_main" / "log.csv").exists():
        log = pd.read_csv(d / "act_main" / "log.csv", header=None,
                          names=["protein", "length", "status", "recycling_passes", "seconds", "peak_gpu_gib", "msa_depth"])
        last = log.drop_duplicates("protein", keep="last")
        ext = pd.read_csv(d / "proteins.csv").merge(last.drop(columns="length"), on="protein", how="left")
        has_msa = {f.stem for f in (d / "work" / "processed" / "records").glob("*.json")}
        ext["status"] = [st if isinstance(st, str) else ("not attempted" if pid in has_msa else "no MSA")
                         for pid, st in zip(ext.protein, ext.status)]
        ext["attempts"] = ext.protein.map(log.protein.value_counts()).fillna(0).astype(int)
        ext.to_csv(d / "extraction.csv", index=False)
    ext = pd.read_csv(d / "extraction.csv")
    ok = ext[ext.status == "ok"]
    L = ["", f"extraction: {len(ok)} of {len(ext)} proteins processed ({int(ok.length.sum())} of {int(ext.length.sum())} residues)"
             + "".join(f"; {k}: {v}" for k, v in ext[ext.status != "ok"].status.value_counts().items())]
    if len(ok) < len(ext):
        bad = ext[ext.status != "ok"]
        L.append(f"proteins not processed: length {int(bad.length.min())} to {int(bad.length.max())} residues (median {bad.length.median():.0f}); "
                 f"processed: {int(ok.length.min())} to {int(ok.length.max())} (median {ok.length.median():.0f})")
    L.append(f"processed proteins: MSA depth given to the model {int(ok.msa_depth.min())} to {int(ok.msa_depth.max())} "
             f"(median {ok.msa_depth.median():.0f}); at the limit of 4,096 sequences: {int((ok.msa_depth >= 4096).sum())}; "
             f"peak GPU memory up to {ok.peak_gpu_gib.max():.1f} GiB; {ok.seconds.sum() / 3600:.1f} h in all")
    for cs, g in raw[raw.layer == 47].groupby("concept_set"):
        x = g.iloc[0]
        L.append(f"{cs}: {int(x.n_proteins)} proteins and {int(x.n_residues)} residues in the probes "
                 f"(committed: {int(x.committed_n_proteins)} and {int(x.committed_n_residues)})")
    # The pilot proteins were extracted again in the main run. pilot_check.csv is rebuilt when the
    # activations are present (they are not in the release).
    if (d / "act_pilot1").exists() and (d / "act_main").exists():
        rows = []
        for tag in ("pilot1", "pilot3"):
            for q in sorted(x for x in (d / f"act_{tag}").iterdir() if x.is_dir()):
                for layer in (20, 47):
                    a, b = q / f"L{layer}_rec1.npy", d / "act_main" / q.name / f"L{layer}_rec1.npy"
                    if a.exists() and b.exists():
                        rows.append(dict(pilot=tag, protein=q.name, layer=layer,
                                         max_abs_difference=float(np.abs(np.load(a) - np.load(b)).max())))
        pd.DataFrame(rows).to_csv(d / "pilot_check.csv", index=False)
    if (d / "pilot_check.csv").exists():
        k = pd.read_csv(d / "pilot_check.csv")
        L.append(f"pilot proteins extracted again in the main run: {k.protein.nunique()} proteins, layers 20 and 47, pilots with one "
                 f"and with three recycling steps; largest absolute difference of an activation {k.max_abs_difference.max():.3g}")
    return L


def b1():
    pr, ps = OUT / "audit7_boltz" / "probe_raw.csv", OUT / "audit7_boltz" / "probe_sae.csv"
    if not pr.exists() or not ps.exists():
        return ["B1: results not complete"], []
    L, P = ["### B1. Boltz-1 probing, rebuilt from public parts"], []
    raw, sae = pd.read_csv(pr), pd.read_csv(ps)
    # The probe script writes its file after each representation, so a run in progress leaves a partial file.
    cells = {(layer, cs) for layer in (20, 47) for cs in ("secondary", "swissprot")}
    if (set(zip(raw.layer, raw.concept_set)) != cells
            or sae.groupby(["layer", "concept_set"]).representation.nunique().reindex(sorted(cells)).fillna(0).min() < 3):
        return ["B1: results not complete"], []
    lab = pd.read_csv(OUT / "audit7_boltz" / "labels" / "label_counts.csv")
    same = int((lab.pos_residues == lab.committed_pos_residues).sum())
    L += ["", f"labels: {same} of {len(lab)} concepts have the committed number of positive residues; the others: "
              + "; ".join(f"{r.concept} {r.pos_residues} (committed {int(r.committed_pos_residues)})"
                          for r in lab[lab.pos_residues != lab.committed_pos_residues].itertuples())]
    L += boltz_extraction(raw)
    s = sae.groupby(["layer", "concept_set", "concept", "arm"]).agg(f1=("f1", "mean"), committed=("committed_f1", "first")).reset_index()
    r = raw.rename(columns={"committed_f1": "committed"})[["layer", "concept_set", "concept", "arm", "f1", "committed"]]
    for layer in sorted(raw.layer.unique()):
        for cs in ("secondary", "swissprot"):
            L += ["", f"layer {layer}, {cs}: F1 by concept (raw activation; SAE code, mean of three seeds)",
                  "concept | raw committed | raw std | raw std_clip | raw center | raw none | SAE committed | SAE std | SAE std_clip"]
            for c in r[(r.layer == layer) & (r.concept_set == cs)].concept.unique():
                a = r[(r.layer == layer) & (r.concept == c) & (r.concept_set == cs)].set_index("arm")
                b = s[(s.layer == layer) & (s.concept == c) & (s.concept_set == cs)].set_index("arm")
                L.append(f"{c} | {a.committed.iloc[0]:.3f} | " + " | ".join(f"{a.f1[k]:.3f}" for k in ("std", "std_clip", "center", "none"))
                         + f" | {b.committed.iloc[0]:.3f} | {b.f1['std']:.3f} | {b.f1['std_clip']:.3f}")
    # reproduction criteria, layer 47, published scaling
    a = r[(r.layer == 47) & (r.arm == "std")]
    sec = a[a.concept_set == "secondary"]
    sw = a[a.concept_set == "swissprot"]
    d_sec = (sec.f1 - sec.committed).abs()
    mad = float((sw.f1 - sw.committed).abs().mean())
    ok = bool(d_sec.max() <= 0.02 and mad <= 0.05)
    L += ["", f"reproduction, layer 47, raw probe, published scaling: largest absolute difference over helix, strand, coil "
              f"{d_sec.max():.3f} (criterion 0.02); mean absolute difference over {len(sw)} SwissProt concepts {mad:.3f} "
              f"(criterion 0.05); criteria {'met' if ok else 'not met'}"]
    for layer in sorted(raw.layer.unique()):
        for name, t in (("raw probe", r), ("SAE probe", s)):
            t = t[(t.layer == layer) & (t.arm == "std")]
            for cs in ("secondary", "swissprot"):
                u = t[t.concept_set == cs]
                L.append(f"layer {layer}, {name}, {cs}: mean absolute difference from the committed F1 {float((u.f1 - u.committed).abs().mean()):.3f}, "
                         f"largest {float((u.f1 - u.committed).abs().max()):.3f}")
    # predictions
    piv = s.pivot_table(index=["layer", "concept_set", "concept"], columns="arm", values="f1")
    ch = (piv["std_clip"] - piv["std"]).reset_index(name="change")
    sec = ch[ch.concept_set == "secondary"]
    P.append(pred("B1", "a", "Secondary structure: clipping does not change the F1 of the SAE probe",
                  "absolute change below 0.005 for each of the three concepts at both layers",
                  f"largest absolute change {sec.change.abs().max():.4f}", bool(sec.change.abs().max() < 0.005)))
    sw = ch[ch.concept_set == "swissprot"].groupby("layer").change.mean()
    P.append(pred("B1", "b", "SwissProt concepts: clipping does not change the mean F1 of the SAE probe",
                  "absolute value of the mean change over the 12 concepts below 0.01 at both layers",
                  "; ".join(f"layer {k}: {v:+.4f}" for k, v in sw.items()), bool(sw.abs().max() < 0.01)))
    rp = r[r.concept_set == "swissprot"].pivot_table(index=["layer", "concept"], columns="arm", values="f1")
    sp = piv.xs("swissprot", level="concept_set")
    gap_std = (rp["std"] - sp["std"]).groupby("layer").mean()
    gap_clip = (rp["std_clip"] - sp["std_clip"]).groupby("layer").mean()
    P.append(pred("B1", "c", "The gap between the raw probe and the SAE probe does not depend on clipping",
                  "mean over the 12 SwissProt concepts of raw minus SAE changes by less than 0.01 when both are clipped",
                  "; ".join(f"layer {k}: {gap_std[k]:.3f} published scaling, {gap_clip[k]:.3f} clipped" for k in gap_std.index),
                  bool((gap_clip - gap_std).abs().max() < 0.01)))
    # Everything below adds lines only; no prediction reads a value computed here.
    per_seed = sae.pivot_table(index=["layer", "concept_set", "concept", "representation"], columns="arm", values="f1")
    clip_seed = per_seed["std_clip"] - per_seed["std"]
    L += ["", f"SAE probe, clipped minus published scaling, each SAE and concept ({len(clip_seed)} values): "
              f"{clip_seed.min():+.4f} to {clip_seed.max():+.4f}"]
    raw_wide = raw.pivot_table(index=["layer", "concept_set", "concept"], columns="arm", values="f1")
    clip_raw = raw_wide["std_clip"] - raw_wide["std"]
    L.append(f"raw probe, clipped minus published scaling, each concept ({len(clip_raw)} values): "
             f"{clip_raw.min():+.4f} to {clip_raw.max():+.4f}")
    L += ["", "Reported without a prediction: centring and no scaling (SAE: the first of the three SAEs of each layer)",
          "representation | layer | set | arm | mean change of F1 against the published scaling (range over concepts) | "
          "fits at the limit of 2,000 iterations"]
    first = sae[sae.representation == sorted(sae.representation.unique())[0]]
    for label, tab in (("raw", raw), ("SAE", first)):
        wide = tab.pivot_table(index=["layer", "concept_set", "concept"], columns="arm", values="f1")
        at_limit = tab.groupby(["layer", "concept_set", "arm"]).max_iter_reached.sum()
        n_fits = tab.groupby(["layer", "concept_set", "arm"]).size() * 5
        for arm in ("center", "none"):
            delta = (wide[arm] - wide["std"]).groupby(["layer", "concept_set"])
            for (layer, cs), v in delta:
                L.append(f"{label} | {layer} | {cs} | {arm} | {v.mean():+.4f} ({v.min():+.4f} to {v.max():+.4f}) | "
                         f"{int(at_limit[(layer, cs, arm)])} of {int(n_fits[(layer, cs, arm)])}")
    L.append("fits at the limit with the published scaling: raw "
             f"{int(raw[raw.arm == 'std'].max_iter_reached.sum())}, SAE {int(sae[sae.arm == 'std'].max_iter_reached.sum())}")
    for name in ("raw", "sae"):
        f = pd.read_csv(OUT / "audit7_boltz" / f"folds_{name}.csv")
        g = f.groupby(["layer", "concept_set"]).agg(columns=("columns", "mean"), rare=("rare_lt1pct", "mean"), n_fit=("n_fit", "min"),
                                                    outside=("share_outside", "mean"), zmax=("max_abs_z_held_out", "max")).reset_index()
        L += ["", f"folds, {name}: layer | set | columns | columns nonzero in under 1% of fitting residues | smallest fitting set | "
                  "share of held-out values outside the fitting range | largest absolute standardized held-out value"]
        L += [f"{int(x.layer)} | {x.concept_set} | {x.columns:.0f} | {x.rare:.1f} | {int(x.n_fit)} | {x.outside:.2e} | {x.zmax:.1f}"
              for x in g.itertuples()]
    pc = OUT / "audit7_boltz" / "probe_control.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        j = c.merge(r[(r.layer == 47) & (r.arm == "std")], on=["concept_set", "concept"], suffixes=("_control", ""))
        L += ["", "negative control (labels exchanged between proteins of similar length, layer 47, raw probe): "
                  + "; ".join(f"{x.concept} {x.f1_control:.3f} (with the true labels {x.f1:.3f})" for x in j.itertuples())]
    pk = OUT / "audit7_boltz" / "sae_check.csv"
    if pk.exists():
        k = pd.read_csv(pk).groupby("layer").agg(rel=("relative_mse_mean", "mean"), pub=("published_relative_mse_mean", "mean"),
                                                 act=("mean_active", "mean"))
        L += ["", "SAE codes of the rebuilt activations: " + "; ".join(
            f"layer {i}: reconstruction error relative to the variance {x.rel:.3f} (published evaluation {x.pub:.3f}), "
            f"{x.act:.0f} active latents per residue" for i, x in k.iterrows())]
        kk = pd.read_csv(pk)
        kk = kk[kk.concept_set == "secondary"]
        L.append("share of the 2,048 latents that are nonzero on a residue of the secondary-structure proteins (published): "
                 + "; ".join(f"layer {int(x.layer)} seed {int(x.seed)}: {x.fraction_latents_active:.4f} "
                             f"({x.published_fraction_features_active:.4f})" for x in kk.itertuples())
                 + f"; equal for {int((kk.fraction_latents_active == kk.published_fraction_features_active).sum())} of {len(kk)} SAEs")
    return L, P


# ----------------------------------------------------------------------------- B2
def b2():
    ps = OUT / "audit7_itfm" / "summary.csv"
    if not ps.exists():
        return ["B2: results not complete"], []
    L, P = ["### B2. interpreTFM gene-level read-out, CosMx section, Geneformer layer 2"], []
    s = pd.read_csv(ps).set_index(["representation", "arm"])
    per = pd.read_csv(OUT / "audit7_itfm" / "per_split.csv")
    L += ["", "representation | arm | mean test AUROC over five splits (sd) | published | concepts per split"]
    for (rep, arm), x in s.iterrows():
        n = per[(per.representation == rep) & (per.arm == arm)].n_concepts.mean()
        pub = f"{x.published:.3f}" if np.isfinite(x.published) else "none"
        L.append(f"{rep} | {arm} | {x['mean']:.3f} ({x['std']:.3f}) | {pub} | {n:.0f}")
    dev = {k: s.loc[k, "mean"] - s.loc[k, "published"] for k in s.index if np.isfinite(s.loc[k, "published"])}
    L += ["", "reproduction (criterion: within 0.03 of the published value): "
              + "; ".join(f"{r} {a} {v:+.3f}" for (r, a), v in dev.items())
              + f"; criterion {'met' if all(abs(v) <= 0.03 for v in dev.values()) else 'not met'}"]
    piv = per.pivot_table(index=["representation", "split"], columns="arm", values="mean_auroc")
    for rep in ("sae", "hidden"):
        t = piv.loc[rep]
        for a, b in (("standardize_clip", "standardize"), ("center", "standardize"), ("none", "standardize")):
            d = t[a] - t[b]
            L.append(f"{rep}, {a} minus {b}: mean {d.mean():+.4f}, range over splits {d.min():+.4f} to {d.max():+.4f}")
    g_clip = (piv.loc["sae"]["standardize_clip"] - piv.loc["sae"]["standardize"]).mean()
    g_cen = (piv.loc["sae"]["center"] - piv.loc["sae"]["standardize"]).mean()
    P.append(pred("B2", "a", "Clipping recovers at least half of the centring gain of the SAE probe",
                  "SAE: standardize_clip minus standardize at least half of center minus standardize",
                  f"clipping {g_clip:+.4f}; centring {g_cen:+.4f}", bool(g_clip >= 0.5 * g_cen)))
    h = (piv.loc["hidden"]["standardize_clip"] - piv.loc["hidden"]["standardize"]).mean()
    P.append(pred("B2", "b", "Clipping does not change the probe on the raw hidden state",
                  "raw: absolute value of standardize_clip minus standardize below 0.01", f"{h:+.4f}", bool(abs(h) < 0.01)))
    gap = {a: s.loc[("hidden", a), "mean"] - s.loc[("sae", a), "mean"] for a in ("standardize", "standardize_clip", "center", "none")}
    L.append("raw minus SAE: " + "; ".join(f"{a} {v:+.3f}" for a, v in gap.items())
             + "; published 0.061 standardized and 0.025 centred")
    f = pd.read_csv(OUT / "audit7_itfm" / "folds.csv")
    f = f[f.arm == "standardize"].groupby("representation").mean(numeric_only=True)
    L += ["", "fitting sets (mean over splits): " + "; ".join(
        f"{rep}: {x.n_tv:.0f} fitting genes, {x.columns_kept:.0f} columns, {x.nonzero_in_under_1pct_of_fitting_genes:.0f} nonzero in under 1% "
        f"of the fitting genes, {x.nonzero_in_one_fitting_gene:.0f} nonzero in one, "
        f"{x.one_gene_over_half_of_column_sum:.0f} with one gene holding over half of the column sum, "
        f"{x.columns_with_fitting_z_above_10:.0f} with a standardized fitting value above 10, "
        f"largest absolute standardized fitting value {x.max_abs_z_fitting:.1f}, largest absolute standardized held-out value "
        f"{x.max_abs_z_held_out:.1f}, share of held-out values outside the fitting range {x.share_held_out_outside_range:.4f}"
        for rep, x in f.iterrows())]
    z = pd.read_csv(OUT / "audit7_itfm" / "folds.csv")
    z = z[z.arm == "standardize"].groupby("representation")
    L.append("largest absolute standardized value over the splits: " + "; ".join(
        f"{rep}: held-out genes {x.max_abs_z_held_out.min():.1f} to {x.max_abs_z_held_out.max():.1f} "
        f"(mean {x.max_abs_z_held_out.mean():.1f}), fitting genes {x.max_abs_z_fitting.min():.1f} to {x.max_abs_z_fitting.max():.1f}"
        for rep, x in z))
    pi = OUT / "audit7_itfm" / "means_info.json"
    if pi.exists():
        info = json.loads(pi.read_text())
        i, q = info["info"], info["published_metrics"]["sae_qc"]
        L += ["", f"forward pass: {i['n_cells']} cells, {i['tokens_of_panel_genes']} tokens of panel genes, {i['genes_observed']} genes "
                  f"observed, mean number of active latents per token {i['mean_active_latents_per_token']:.1f} "
                  f"(quality record of the released SAE: {q['l0_mean']:.1f}), peak GPU memory {i['peak_gpu_gib']} GiB"]
    pc = OUT / "audit7_itfm" / "control.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        L += ["", "negative control (concept labels permuted between genes, split 0): "
                  + "; ".join(f"{x.representation} {x.arm} {x.auroc:.3f}" for x in c.itertuples())]
    return L, P


# Values of Supplementary Table S3 of the interpreTFM study as pinned in its repository
# (maiziezhoulab/interpreTFM at cbfd673, tests/reproduction/expected.py, lines 76 to 93): mean
# test AUROC of the gene-level probe on the raw hidden state and on the SAE latents, with
# per-feature standardization and with centring only. These are values of that repository,
# read before the plan of round 7 was written; they are not results of this work.
ITFM_PUBLISHED = {
    "CosMx, scGPT layer 2": ((0.678, 0.685), (0.636, 0.680)),
    "CosMx, Geneformer layer 2": ((0.681, 0.684), (0.620, 0.659)),
    "CosMx, C2S-Scale layer 14": ((0.745, 0.740), (0.666, 0.732)),
    "Xenium, scGPT layer 3": ((0.662, 0.662), (0.592, 0.630)),
    "Xenium, Geneformer layer 2": ((0.666, 0.669), (0.608, 0.636)),
    "Xenium, C2S-Scale layer 14": ((0.678, 0.673), (0.613, 0.680)),
}


def itfm_published() -> list[dict]:
    rows = []
    for name, ((r_std, r_cen), (s_std, s_cen)) in ITFM_PUBLISHED.items():
        rows.append(dict(layer=name, raw_std=r_std, raw_center=r_cen, sae_std=s_std, sae_center=s_cen,
                         sae_gain=s_cen - s_std, raw_gain=r_cen - r_std, gap_std=r_std - s_std, gap_center=r_cen - s_cen))
    return rows


def b2_published() -> list[str]:
    rows = itfm_published()
    L = ["### B2. interpreTFM, values of its repository for six layers (not results of this work)", "",
         "layer | raw standardized | raw centred | SAE standardized | SAE centred | SAE centred minus standardized | "
         "raw centred minus standardized | raw minus SAE standardized | raw minus SAE centred"]
    for r in rows:
        L.append(f"{r['layer']} | {r['raw_std']:.3f} | {r['raw_center']:.3f} | {r['sae_std']:.3f} | {r['sae_center']:.3f} | "
                 f"{r['sae_gain']:+.3f} | {r['raw_gain']:+.3f} | {r['gap_std']:+.3f} | {r['gap_center']:+.3f}")
    for key, label in (("sae_gain", "SAE, centred minus standardized"), ("raw_gain", "raw, centred minus standardized"),
                       ("gap_std", "raw minus SAE, standardized"), ("gap_center", "raw minus SAE, centred")):
        v = [r[key] for r in rows]
        L.append(f"{label}: {min(v):+.3f} to {max(v):+.3f}")
    L.append(f"layers with raw above SAE: standardized {sum(r['gap_std'] > 0 for r in rows)} of {len(rows)}; "
             f"centred {sum(r['gap_center'] > 0 for r in rows)} of {len(rows)}")
    L.append("the test of that repository asserts the order raw above SAE on the standardized values at "
             "tests/reproduction/test_model_stages.py, line 314 (commit cbfd673)")
    return L


# ----------------------------------------------------------------------------- B3
def b3():
    p = OUT / "audit7_saffron" / "results.csv"
    if not p.exists():
        return ["B3: results not complete"], []
    L, P = ["### B3. SAFFRON read-out, colorectal tutorial data"], []
    d = pd.read_csv(p)
    pc = OUT / "audit7_saffron" / "checks.txt"
    if pc.exists():
        chk = pc.read_text().strip().splitlines()
        L += [""] + chk
        m = re.search(r"fewer than 1% of spots: (\d+); in at most five spots: (\d+); never: (\d+)", pc.read_text())
        if m:
            rare, five, never = (int(g) for g in m.groups())
            L.append(f"latents nonzero in at least one spot and in fewer than 1% of spots: {rare - never}; "
                     f"in one to five spots: {five - never}")
    models = [m for m in d.model.unique() if m in ("omp_2", "omp_20") or "ridge" in m.lower()]
    L += ["", "cross-validated R2, seed 0 (the published folds) and mean over seeds 0 to 9", "model | arm | seed 0 | mean of ten seeds (range)"]
    for mdl in models:
        for arm in d.arm.unique():
            x = d[(d.model == mdl) & (d.arm == arm)].set_index("seed").r2
            L.append(f"{mdl} | {arm} | {x[0]:.4f} | {x.mean():.4f} ({x.min():.4f} to {x.max():.4f})")
    ridge = [m for m in models if "ridge" in m.lower()][0]
    t = d[d.model == ridge].pivot(index="seed", columns="arm", values="r2")
    d1, d2 = (t["fold"] - t["all_rows"]).abs().max(), (t["fold_clip"] - t["fold"]).abs().max()
    P.append(pred("B3", "a", "The ridge read-out on the Batch Top-k code does not depend on where the scaler is fitted or on clipping",
                  "per-fold scaler changes the cross-validated R2 by less than 0.02; clipping by less than 0.02",
                  f"largest change over ten seeds: per-fold scaler {d1:.4f}; clipping {d2:.4f}", bool(d1 < 0.02 and d2 < 0.02)))
    return L, P


def lown_cells(d: pd.DataFrame) -> pd.DataFrame:
    """Mean test Spearman of each probe and arm in each cell (data set and training size)."""
    return d.pivot_table(index=["dataset", "train_size"], columns=["model", "conv"], values="test_spearman")


def b5():
    """Low-N fitness probes with every column clipped (outputs/audit_round7_lown_note.md)."""
    p = OUT / "audit7_lown" / "results.csv"
    if not p.exists():
        return ["B5: results not complete"], []
    d = pd.read_csv(p)
    L, P = ["### B5. Low-N fitness probes, every column clipped (audit_round7_lown_note.md)"], []
    c = lown_cells(d)
    runs = d.groupby(["dataset", "train_size", "model", "conv"]).size()
    L += ["", f"fits: {len(d)}, {len(d) // d.conv.nunique()} per arm; cells (data set and training size): {len(c)}; runs per cell, probe and arm: "
              f"{int(runs.min())} to {int(runs.max())}; runs without a test Spearman: {int(d.test_spearman.isna().sum())}"]
    lead = {a: c[("sae", a)] - c[("ft", a)] for a in ("standard", "clip_all")}
    a, b = float(lead["standard"].mean()), float(lead["clip_all"].mean())
    L.append(f"mean lead of the SAE probe over the cells: standard {a:+.4f}; clip_all {b:+.4f}; change {b - a:+.4f}")
    ch = lead["clip_all"] - lead["standard"]
    L.append(f"change of the lead in a cell: {ch.min():+.4f} to {ch.max():+.4f}; median absolute change {ch.abs().median():.4f}")
    for arm in ("standard", "clip_all"):
        L.append(f"{arm}: SAE ahead in {int((lead[arm] > 0).sum())} of {len(c)} cells")
    L.append(f"sign of the lead the same under both arms in {int((np.sign(lead['clip_all']) == np.sign(lead['standard'])).sum())} "
             f"of {len(c)} cells")
    for m, label in (("sae", "SAE probe"), ("ft", "dense probe")):
        x = c[(m, "clip_all")] - c[(m, "standard")]
        L.append(f"{label}, clip_all minus standard over the cells: mean {x.mean():+.4f} ({x.min():+.4f} to {x.max():+.4f}); "
                 f"higher in {int((x > 0).sum())} of {len(x)} cells; "
                 f"mean test Spearman {c[(m, 'standard')].mean():.4f} standard, {c[(m, 'clip_all')].mean():.4f} clip_all")
    out = d[d.conv == "standard"].pivot_table(index="train_size", columns="model", values="share_test_outside")
    by = c.groupby(level="train_size").mean()
    L += ["", "by training size (mean over six data sets)",
          "size | dense standard | dense clip_all | SAE standard | SAE clip_all | lead standard | lead clip_all | "
          "share of standardized test values outside the training range: dense, SAE | rise under clip_all: dense, SAE"]
    for n in by.index:
        r = by.loc[n]
        L.append(f"{n} | {r[('ft', 'standard')]:.4f} | {r[('ft', 'clip_all')]:.4f} | {r[('sae', 'standard')]:.4f} | "
                 f"{r[('sae', 'clip_all')]:.4f} | {r[('sae', 'standard')] - r[('ft', 'standard')]:+.4f} | "
                 f"{r[('sae', 'clip_all')] - r[('ft', 'clip_all')]:+.4f} | {out.loc[n, 'ft']:.4f}, {out.loc[n, 'sae']:.4f} | "
                 f"{r[('ft', 'clip_all')] - r[('ft', 'standard')]:+.4f}, {r[('sae', 'clip_all')] - r[('sae', 'standard')]:+.4f}")
    rise = {m: by[(m, "clip_all")] - by[(m, "standard")] for m in ("ft", "sae")}
    small = [n for n in by.index if n <= 8]
    L.append("share of the summed rise over the training sizes that falls on sizes 6 and 8: "
             + "; ".join(f"{label} {100 * rise[m].loc[small].sum() / rise[m].sum():.0f}%" for m, label in (("ft", "dense"), ("sae", "SAE"))))
    std = d[d.conv == "standard"]
    ncol = {"ft": 1280, "sae": 4096}
    L += ["", "per training size, published scaling: rows that fit the scaler | expected share outside the range for exchangeable "
              "rows, 2/(n+1) | penalties chosen (dense; SAE) | SAE columns not constant in the training rows: mean (min to max) | "
              "upper bound of the SAE share outside the range over the columns that are not constant"]
    for n, g in std.groupby("train_size"):
        nt = int(g.n_train.iloc[0])
        assert g.n_train.nunique() == 1
        pen = "; ".join(", ".join(f"{a:g}" for a in sorted(g[g.model == m].alpha.unique())) for m in ("ft", "sae"))
        sae = g[g.model == "sae"]
        assert (g[g.model == "ft"].columns_not_constant == ncol["ft"]).all()
        bound = (sae.share_test_outside * ncol["sae"] / sae.columns_not_constant).mean()
        L.append(f"{n} | {nt} | {2 / (nt + 1):.4f} ({200 / (nt + 1):.1f}%) | {pen} | {sae.columns_not_constant.mean():.0f} "
                 f"({int(sae.columns_not_constant.min())} to {int(sae.columns_not_constant.max())}) of {ncol['sae']} | "
                 f"{bound:.4f} ({100 * bound:.1f}%)")
    stored = OUT / "lownsae_summary.csv"
    if stored.exists():
        w = pd.read_csv(stored).pivot_table(index=["dataset", "train_size"], columns="conv", values="diff")
        L += ["", f"earlier run, clipping of rare columns only: mean lead {w['clip_rare'].mean():+.4f} "
                  f"(standard {w['standard'].mean():+.4f}); largest change of a cell {(w['clip_rare'] - w['standard']).abs().max():.4f}"]
    P.append(pred("B5", "a", "Clipping every column leaves the mean lead of the SAE probe of the low-N pipeline unchanged",
                  "absolute change of the mean lead below 0.01",
                  f"lead {a:+.4f} with the published scaling and {b:+.4f} with every column clipped; change {b - a:+.4f}",
                  bool(abs(b - a) < 0.01)))
    return L, P


def main() -> None:
    L, P = ["# Round 7: results against the predictions of audit_round7_plan.md"], []
    for stage in (a1, a2, b1, b2, b3, b5):
        lines, preds = stage()
        L += [""] + lines
        P += preds
        if stage is b2:
            L += [""] + b2_published()
    if P:
        df = pd.DataFrame(P)
        df.to_csv(OUT / "audit7_predictions.csv", index=False)
        L += ["", "### Predictions", "stage | prediction | holds | observed"]
        L += [f"{r.stage} | {r.prediction} | {r.holds} | {r.observed}" for r in df.itertuples()]
        L += ["", f"predictions decided: {len(df)}; hold: {int((df.holds == 'yes').sum())}; do not hold: {int((df.holds == 'no').sum())}"]
    (OUT / "audit7_numbers.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
