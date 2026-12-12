"""Summary of the re-run of the published neuropeptide classifiers (audit6_np_probe.py).

Reads outputs/audit6_np/probe_results.csv (InterPLM layer 18) and probe_results_l60.csv
(ESMC-6B layer 60) and writes outputs/audit6_np_numbers.txt. For each
number of latents N: the published mean test accuracy over the ten folds, the mean of the
re-run with the published scaling, the mean absolute difference between the two per fold
(the reproduction check of outputs/audit_round6_rerun_plan.md), and for each other arm the
mean over folds of the paired difference to the published scaling, with its range over
folds. "selected" is the N with the highest published validation accuracy of each fold.
The last block is the published comparison of the two classifiers: layer 60 with 540
latents minus layer 18 with 320, paired over the ten folds, under each arm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
ARMS = ("std_clip", "center", "none")
def hu(x: float, nd: int = 2) -> str:
    """Round half up after removing float noise. The published accuracies have two decimals,
    so a mean over ten folds can end in an exact 5, and the default formatting would round
    such values up or down by the accident of their binary representation."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(round(float(x), 8))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


NAME = {"std": "published scaling", "std_clip": "clipped", "center": "centred", "none": "unscaled"}


def blocks(d: pd.DataFrame):
    for n in sorted(set(d["n_features"]) & {50, 320, 540, 1000}):
        yield str(n), d[d["n_features"] == n]
    yield "selected", d[d["n_features"] == d["n_best_val_published"]]


def summary(d: pd.DataFrame) -> list[dict]:
    rows = []
    for name, g in blocks(d):
        w = g.pivot(index="fold", columns="arm", values="test_accuracy")
        a = g.pivot(index="fold", columns="arm", values="test_auroc")
        one = g[g["arm"] == "std"].set_index("fold")
        clip = g[g["arm"] == "std_clip"].set_index("fold")
        r = dict(N=name, folds=len(w), published=float(one["published_test_accuracy"].mean()),
                 rerun=float(w["std"].mean()),
                 mean_abs_diff_to_published=float((w["std"] - one["published_test_accuracy"]).abs().mean()),
                 max_abs_diff_to_published=float((w["std"] - one["published_test_accuracy"]).abs().max()),
                 auroc_std=float(a["std"].mean()),
                 selected_rare_median=float(one["selected_rare_lt1pct"].median()),
                 selected_rare_max=int(one["selected_rare_lt1pct"].max()),
                 selected_le10_max=int(one["selected_nonzero_le10"].max()),
                 selected_min_nonzero=int(one["selected_min_nonzero"].min()),
                 n_test=int(one["n_test"].sum()), n_latents_median=float(one["n_features"].median()),
                 clipped_values=int(clip["n_clipped"].sum()),
                 clipped_share=float(clip["n_clipped"].sum() / (one["n_test"] * one["n_features"]).sum()),
                 max_abs_z_test=float(one["max_abs_z_test"].max()),
                 not_converged=int((g["n_iter"] >= 3000).sum()))
        for arm in ARMS:
            x = w[arm] - w["std"]
            r.update({f"{arm}_mean": float(x.mean()), f"{arm}_min": float(x.min()), f"{arm}_max": float(x.max()),
                      f"{arm}_changed": int((x.abs() > 1e-9).sum()), f"{arm}_positive": int((x > 1e-9).sum()),
                      f"{arm}_accuracy": float(w[arm].mean()),
                      f"{arm}_auroc": float((a[arm] - a["std"]).mean())})
        rows.append(r)
    return rows


def comparison(d18: pd.DataFrame, d60: pd.DataFrame) -> list[dict]:
    """Layer 60 at 540 latents minus layer 18 at 320 latents, paired over folds."""
    a = d18[d18["n_features"] == 320].pivot(index="fold", columns="arm", values="test_accuracy")
    b = d60[d60["n_features"] == 540].pivot(index="fold", columns="arm", values="test_accuracy")
    p18 = d18[(d18["n_features"] == 320) & (d18["arm"] == "std")].set_index("fold")["published_test_accuracy"]
    p60 = d60[(d60["n_features"] == 540) & (d60["arm"] == "std")].set_index("fold")["published_test_accuracy"]
    rows = [dict(arm="published", l18=float(p18.mean()), l60=float(p60.mean()), diff=float((p60 - p18).mean()),
                 higher=int((p60 > p18).sum()), sd=float((p60 - p18).std(ddof=1)),
                 p_t=float(ttest_1samp(p60 - p18, 0.0).pvalue), p_w=float(wilcoxon(p60 - p18).pvalue))]
    for arm in ("std",) + ARMS:
        x = b[arm] - a[arm]
        ch = x - (b["std"] - a["std"])               # change of the paired difference against the published scaling
        rows.append(dict(arm=arm, l18=float(a[arm].mean()), l60=float(b[arm].mean()), diff=float(x.mean()),
                         higher=int((x > 0).sum()), sd=float(x.std(ddof=1)),
                         p_t=float(ttest_1samp(x, 0.0).pvalue), p_w=float(wilcoxon(x).pvalue), change=float(ch.mean()),
                         change_min=float(ch.min()), change_max=float(ch.max()), change_lower=int((ch < -1e-9).sum())))
    return rows


def posthoc_rows(d: pd.DataFrame) -> list[dict]:
    rows = []
    for (layer, n), x in d.groupby(["layer", "n_features"]):
        te = x.pivot(index="fold", columns="arm", values="test_accuracy")
        tr = x.pivot(index="fold", columns="arm", values="train_accuracy")
        one = x[x["arm"] == "std"]
        r = dict(layer=int(layer), n=int(n), sd_median=float(one["sd_median"].mean()),
                 sd_p10=float(one["sd_p10"].mean()), sd_p90=float(one["sd_p90"].mean()))
        for arm in ("std", "gscale", "center"):
            r[arm + "_test"], r[arm + "_train"] = float(te[arm].mean()), float(tr[arm].mean())
        r["gscale_minus_std"] = float((te["gscale"] - te["std"]).mean())
        r["gscale_minus_std_maxabs"] = float((te["gscale"] - te["std"]).abs().max())
        r["gscale_minus_center"] = float((te["gscale"] - te["center"]).mean())
        rows.append(r)
    return rows


def posthoc(d: pd.DataFrame) -> list[str]:
    L = []
    for r in posthoc_rows(d):
        L.append(f"layer {r['layer']}, {r['n']} latents: fitting SD of the selected latents, mean over folds of the median "
                 f"{r['sd_median']:.3f} (10th and 90th percentile {r['sd_p10']:.3f} and {r['sd_p90']:.3f}); test accuracy "
                 f"published scaling {r['std_test']:.2f}, common divisor {r['gscale_test']:.2f}, centred {r['center_test']:.2f}; "
                 f"training accuracy {r['std_train']:.2f}, {r['gscale_train']:.2f}, {r['center_train']:.2f}; common divisor minus "
                 f"published scaling {r['gscale_minus_std']:+.2f} (largest |difference| in a fold "
                 f"{r['gscale_minus_std_maxabs']:.2f}); common divisor minus centred {r['gscale_minus_center']:+.2f}")
    return L


def converged_rows(c: pd.DataFrame, d18: pd.DataFrame, d60: pd.DataFrame) -> list[dict]:
    """Fits with tol = 1e-8 (audit6_np_converged.py) beside those at the published tolerance."""
    rows = []
    for (layer, n), x in c.groupby(["layer", "n_features"]):
        w = x.pivot(index="fold", columns="arm", values="test_accuracy")
        it = x.pivot(index="fold", columns="arm", values="n_iter")
        pub = (d18 if layer == 18 else d60)
        pub = pub[pub["n_features"] == n]
        wp = pub.pivot(index="fold", columns="arm", values="test_accuracy")
        ip = pub.pivot(index="fold", columns="arm", values="n_iter")
        r = dict(layer=int(layer), n=int(n))
        for arm in ("std", "std_clip", "center", "none", "gscale"):
            r[arm] = float(w[arm].mean())
            r[arm + "_iter"] = (int(it[arm].min()), int(it[arm].max()))
            if arm in wp:
                r[arm + "_pub"] = float(wp[arm].mean())
                r[arm + "_pub_iter"] = (int(ip[arm].min()), int(ip[arm].max()))
                r[arm + "_maxabs"] = float((w[arm] - wp[arm]).abs().max())
            if arm != "std":
                x_ = w[arm] - w["std"]
                r[arm + "_d"], r[arm + "_dmin"], r[arm + "_dmax"] = float(x_.mean()), float(x_.min()), float(x_.max())
                r[arm + "_higher"] = int((x_ > 1e-9).sum())
        rows.append(r)
    return rows


def converged_comparison(c: pd.DataFrame, n18: int, n60: int) -> list[dict]:
    a = c[(c["layer"] == 18) & (c["n_features"] == n18)].pivot(index="fold", columns="arm", values="test_accuracy")
    b = c[(c["layer"] == 60) & (c["n_features"] == n60)].pivot(index="fold", columns="arm", values="test_accuracy")
    out = []
    for arm in ("std", "std_clip", "center", "none"):
        x = b[arm] - a[arm]
        out.append(dict(arm=arm, l18=float(a[arm].mean()), l60=float(b[arm].mean()), diff=float(x.mean()),
                        sd=float(x.std(ddof=1)), higher=int((x > 0).sum()), p_t=float(ttest_1samp(x, 0.0).pvalue)))
    return out


def converged(c: pd.DataFrame, d18: pd.DataFrame, d60: pd.DataFrame) -> list[str]:
    L = []
    for r in converged_rows(c, d18, d60):
        L.append(f"layer {r['layer']}, {r['n']} latents")
        for arm in ("std", "std_clip", "center", "none", "gscale"):
            t = f"  {NAME.get(arm, 'common divisor')}: mean test accuracy {r[arm]:.2f}, iterations {r[arm + '_iter'][0]} to {r[arm + '_iter'][1]}"
            if arm + "_pub" in r:
                t += (f"; at the published tolerance {r[arm + '_pub']:.2f}, iterations {r[arm + '_pub_iter'][0]} to "
                      f"{r[arm + '_pub_iter'][1]}; largest |change| of a fold {r[arm + '_maxabs']:.2f}")
            if arm != "std":
                t += (f"; minus published scaling {r[arm + '_d']:+.3f} (range {r[arm + '_dmin']:+.2f} to {r[arm + '_dmax']:+.2f}; "
                      f"higher in {r[arm + '_higher']} of 10 folds)")
            L.append(t)
    for n18, n60, title in ((320, 540, "layer 60 with 540 latents minus layer 18 with 320"),
                            (1000, 1000, "layer 60 minus layer 18, both with 1,000 latents (not listed in the plan)")):
        L.append(title)
        for r in converged_comparison(c, n18, n60):
            L.append(f"  {NAME[r['arm']]}: layer 18 {r['l18']:.2f}, layer 60 {r['l60']:.2f}, difference {r['diff']:+.2f} points "
                     f"(SD over folds {r['sd']:.2f}; layer 60 higher in {r['higher']} of 10 folds; paired t test p = {r['p_t']:.2f})")
    return L


def enzyme_rows(e: pd.DataFrame) -> list[dict]:
    rows = []
    for (pooling, seed), x in e.groupby(["pooling", "seed"], sort=False):
        x = x.set_index("arm")
        r = dict(pooling=pooling, seed=int(seed), **{k: int(x.iloc[0][k]) for k in (
            "n", "n_classes", "n_train", "n_test", "rare_lt1pct", "nonzero_le10", "never_nonzero", "nonzero_once",
            "test_above_fit_max")})
        for arm in x.index:
            for m in ("top1", "top5", "auroc", "train_top1"):
                r[f"{arm}_{m}"] = float(x.loc[arm, m])
            r[f"{arm}_iter"] = int(x.loc[arm, "n_iter"])
        r["n_outside"] = int(x.loc["std", "n_outside"])
        r["max_abs_z"] = float(x.loc["std", "max_abs_z_test"])
        r["max_abs_z_clip"] = float(x.loc["std_clip", "max_abs_z_test"])
        rows.append(r)
    return rows


def enzyme(e: pd.DataFrame) -> list[str]:
    L, rows = [], enzyme_rows(e)
    for r in rows:
        L.append(f"pooling {r['pooling']}, split seed {r['seed']}: proteins {r['n']}, classes {r['n_classes']}, training "
                 f"{r['n_train']}, test {r['n_test']}; of 16,384 latents nonzero in fewer than 1% of the training proteins "
                 f"{r['rare_lt1pct']} ({100 * r['rare_lt1pct'] / 16384:.1f}%), in at most ten {r['nonzero_le10']}, in one "
                 f"{r['nonzero_once']}, in none {r['never_nonzero']}; held-out values outside the fitting range "
                 f"{r['n_outside']} ({100 * r['n_outside'] / (r['n_test'] * 16384):.3f}%); largest |standardized held-out value| "
                 f"{r['max_abs_z']:.1f}, after clipping {r['max_abs_z_clip']:.1f}")
        for arm in ("binary", "std", "std_clip", "center", "none"):
            L.append(f"  {NAME.get(arm, 'binary')}: top-1 {r[arm + '_top1']:.4f}, top-5 {r[arm + '_top5']:.4f}, AUROC "
                     f"{r[arm + '_auroc']:.4f}, training top-1 {r[arm + '_train_top1']:.4f}, iterations {r[arm + '_iter']}"
                     + ("" if arm in ("binary", "std") else
                        f"; top-1 minus published scaling {100 * (r[arm + '_top1'] - r['std_top1']):+.2f} points "
                        f"({round((r[arm + '_top1'] - r['std_top1']) * r['n_test']):+d} proteins)"))
        L.append(f"  standardized magnitudes minus binary, top-1: {100 * (r['std_top1'] - r['binary_top1']):+.2f} points; "
                 f"clipped minus binary {100 * (r['std_clip_top1'] - r['binary_top1']):+.2f}; centred minus binary "
                 f"{100 * (r['center_top1'] - r['binary_top1']):+.2f}; unscaled minus binary {100 * (r['none_top1'] - r['binary_top1']):+.2f}")
    L += enzyme_means(e, None)
    pad = e[e["pooling"] == "padded"].pivot(index="seed", columns="arm", values="top1") * 100
    for arm in ("std", "std_clip", "center", "none"):
        x = pad[arm] - pad["binary"]
        L.append(f"  {ENZ_NAME[arm]} minus binary, top-1: mean {x.mean():+.2f} points (range {x.min():+.2f} to {x.max():+.2f}; "
                 f"higher in {int((x > 0).sum())} of {len(x)} splits)")
    return L


ENZ_NAME = {"binary": "binary", "std": "published scaling", "std_clip": "clipped", "center": "centred", "none": "unscaled",
            "std_clip_rare": "clipped, latents below 1% only", "std_clip_common": "clipped, latents at or above 1% only",
            "comb_all": "concatenated, scaler fitted on all proteins (published)",
            "comb_train": "concatenated, scaler fitted on the training proteins",
            "comb_train_clip": "concatenated, scaler fitted on the training proteins, clipped"}
ENZ_REF = {"comb_train": "comb_all", "comb_train_clip": "comb_all"}      # reference arm; "std" for the others


def enzyme_mean_rows(e: pd.DataFrame, post: pd.DataFrame | None, comb: pd.DataFrame | None = None) -> list[dict]:
    """Means over the splits of the padded pooling; differences are against the published
    scaling of the same input (ENZ_REF)."""
    x = e[e["pooling"] == "padded"]
    for extra in (post, comb):
        if extra is not None:
            x = pd.concat([x, extra[extra["pooling"] == "padded"]])
    out = []
    t1 = 100 * x.pivot(index="seed", columns="arm", values="top1")
    au = x.pivot(index="seed", columns="arm", values="auroc")
    for arm in [a for a in ENZ_NAME if a in t1]:
        ref = ENZ_REF.get(arm, "std")
        d1, da = t1[arm] - t1[ref], au[arm] - au[ref]
        out.append(dict(arm=arm, splits=len(t1), top1=float(t1[arm].mean()), top1_min=float(t1[arm].min()),
                        top1_max=float(t1[arm].max()), auroc=float(au[arm].mean()), d_top1=float(d1.mean()),
                        d_top1_min=float(d1.min()), d_top1_max=float(d1.max()), higher=int((d1 > 1e-9).sum()),
                        lower=int((d1 < -1e-9).sum()), d_auroc=float(da.mean()), d_auroc_min=float(da.min()),
                        d_auroc_max=float(da.max()), top1_42=float(t1.loc[42, arm]), auroc_42=float(au.loc[42, arm])))
    return out


def enzyme_means(e: pd.DataFrame, post: pd.DataFrame | None) -> list[str]:
    rows = enzyme_mean_rows(e, post)
    L = [f"mean over the {rows[0]['splits']} splits of the padded pooling:"]
    for r in rows:
        if post is not None and r["arm"] not in ("std", "std_clip", "std_clip_rare", "std_clip_common"):
            continue
        L.append(f"  {ENZ_NAME[r['arm']]}: top-1 {r['top1']:.2f}% (range {r['top1_min']:.2f} to {r['top1_max']:.2f}), AUROC {r['auroc']:.4f}"
                 + ("" if r["arm"] == "std" else
                    f"; top-1 minus published scaling {r['d_top1']:+.2f} points (range {r['d_top1_min']:+.2f} to {r['d_top1_max']:+.2f}; "
                    f"higher in {r['higher']}, lower in {r['lower']} of {r['splits']} splits); AUROC minus published scaling "
                    f"{r['d_auroc']:+.4f} (range {r['d_auroc_min']:+.4f} to {r['d_auroc_max']:+.4f})"))
    return L


def enzyme_combined(e: pd.DataFrame, comb: pd.DataFrame, ext: pd.DataFrame | None) -> list[str]:
    """Third published input, and the order of the inputs in each metric."""
    x = pd.concat([e[e["pooling"] == "padded"], comb[comb["pooling"] == "padded"]])
    t1 = 100 * x.pivot(index="seed", columns="arm", values="top1")
    au = x.pivot(index="seed", columns="arm", values="auroc")
    n = len(t1)
    L = ["published values of the study: top-1 0.7885 (binary), 0.8337 (magnitudes), 0.8563 (concatenated); "
         "AUROC 0.9740, 0.9442, 0.9694 (paper/benchmark_microbial_final.json at commit 3438608)",
         "in the published code the scaler of the concatenated input is fitted on all proteins before the split "
         "(poc/benchmark_microbial.py, lines 184 to 186) and the scaler of the magnitudes alone on the training proteins "
         "(lines 147 to 150)"]
    for arm in ("comb_all", "comb_train", "comb_train_clip"):
        r = comb[(comb["arm"] == arm) & (comb["seed"] == 42)].iloc[0]
        L.append(f"  split seed 42, {ENZ_NAME[arm]}: top-1 {r['top1']:.4f}, top-5 {r['top5']:.4f}, AUROC {r['auroc']:.4f}, "
                 f"training top-1 {r['train_top1']:.4f}, iterations {int(r['n_iter'])}, held-out values outside the range of "
                 f"the training values {int(r['n_outside'])}, largest |standardized held-out value| {r['max_abs_z_test']:.1f}")
    L.append(f"mean over the {n} splits of the padded pooling:")
    for r in enzyme_mean_rows(e, None, comb):
        if r["arm"] in ENZ_REF or r["arm"] == "comb_all":
            L.append(f"  {ENZ_NAME[r['arm']]}: top-1 {r['top1']:.2f}% (range {r['top1_min']:.2f} to {r['top1_max']:.2f}), AUROC {r['auroc']:.4f}"
                     + ("" if r["arm"] == "comb_all" else
                        f"; top-1 minus the published arrangement {r['d_top1']:+.2f} points (range {r['d_top1_min']:+.2f} to "
                        f"{r['d_top1_max']:+.2f}; higher in {r['higher']}, lower in {r['lower']} of {n} splits); AUROC "
                        f"{r['d_auroc']:+.4f} (range {r['d_auroc_min']:+.4f} to {r['d_auroc_max']:+.4f})"))
    pairs = [("comb_all", "std", "concatenated as published minus magnitudes as published"),
             ("comb_train", "std", "concatenated minus magnitudes, both with the scaler fitted on the training proteins"),
             ("comb_train_clip", "std_clip", "concatenated minus magnitudes, both clipped"),
             ("comb_all", "std_clip", "concatenated as published minus clipped magnitudes"),
             ("comb_all", "binary", "concatenated as published minus binary"),
             ("comb_train", "binary", "concatenated with the scaler fitted on the training proteins minus binary"),
             ("comb_train_clip", "binary", "concatenated with the scaler fitted on the training proteins and clipped minus binary")]
    L.append("differences in top-1 accuracy, points (published: concatenated minus magnitudes +2.26, concatenated minus binary +6.78):")
    for a, b, text in pairs:
        d = t1[a] - t1[b]
        L.append(f"  {text}: split seed 42 {d.loc[42]:+.2f}; mean {d.mean():+.2f} (range {d.min():+.2f} to {d.max():+.2f}; "
                 f"higher in {int((d > 1e-9).sum())}, lower in {int((d < -1e-9).sum())} of {n} splits)")
    L.append("order of the inputs in macro AUROC (published: binary 0.9740 above magnitudes 0.9442):")
    for a, b, text in [("binary", "std", "binary minus magnitudes with the published scaling"),
                       ("binary", "std_clip", "binary minus clipped magnitudes"),
                       ("binary", "center", "binary minus centred magnitudes"),
                       ("binary", "comb_all", "binary minus concatenated as published"),
                       ("binary", "comb_train", "binary minus concatenated with the scaler fitted on the training proteins")]:
        d = au[a] - au[b]
        L.append(f"  {text}: split seed 42 {d.loc[42]:+.4f}; mean {d.mean():+.4f} (range {d.min():+.4f} to {d.max():+.4f}; "
                 f"binary higher in {int((d > 0).sum())} of {n} splits)")
    L.append("order of the inputs in top-5 accuracy:")
    t5 = 100 * x.pivot(index="seed", columns="arm", values="top5")
    for a, b, text in [("std", "binary", "magnitudes with the published scaling minus binary"),
                       ("std_clip", "binary", "clipped magnitudes minus binary"),
                       ("center", "binary", "centred magnitudes minus binary"),
                       ("none", "binary", "unscaled magnitudes minus binary")]:
        d = t5[a] - t5[b]
        L.append(f"  {text}: mean {d.mean():+.2f} points (range {d.min():+.2f} to {d.max():+.2f}; higher in "
                 f"{int((d > 1e-9).sum())} of {n} splits)")
    if ext is not None:
        L.append("latents at or above 1% of the training proteins with a standardized held-out value above sqrt(n_train):")
        for _, r in ext.iterrows():
            L.append(f"  split seed {int(r['seed'])}: {int(r['extreme_common'])} of {int(r['latents_common'])} latents "
                     f"({100 * r['extreme_common'] / r['latents_common']:.1f}%); below 1%: {int(r['extreme_rare'])} of "
                     f"{int(r['latents_rare'])} ({100 * r['extreme_rare'] / r['latents_rare']:.1f}%); median share of training "
                     f"proteins in which the former are nonzero {100 * r['extreme_common_median_share']:.1f}%; of them below 5% "
                     f"{100 * r['extreme_common_below5pct']:.0f}%, below 10% {100 * r['extreme_common_below10pct']:.0f}% "
                     f"(all latents at or above 1%: {100 * r['common_below5pct']:.0f}% and {100 * r['common_below10pct']:.0f}%); "
                     f"ratio of the held-out value to the largest fitting value, median {r['ratio_median']:.1f} "
                     f"(quartiles {r['ratio_q25']:.1f} and {r['ratio_q75']:.1f})")
        f = lambda c, k=100: f"{k * ext[c].min():.1f} to {k * ext[c].max():.1f}"
        L.append(f"  over the splits: median share {f('extreme_common_median_share')}%; below 5% "
                 f"{100 * ext['extreme_common_below5pct'].min():.0f} to {100 * ext['extreme_common_below5pct'].max():.0f}%; below 10% "
                 f"{100 * ext['extreme_common_below10pct'].min():.0f} to {100 * ext['extreme_common_below10pct'].max():.0f}%; "
                 f"median ratio {f('ratio_median', 1)}")
    return L


def enzyme_posthoc(e: pd.DataFrame, post: pd.DataFrame) -> list[str]:
    L = enzyme_means(e, post)
    a = post[post["arm"] == "std_clip_rare"]
    for _, r in a.iterrows():
        L.append(f"  split seed {int(r['seed'])}: held-out values outside the fitting range {int(r['n_outside'])}, of which in latents "
                 f"below 1% {int(r['n_outside_rare'])}; standardized held-out values above {np.sqrt(r['n_train']):.1f} in absolute value "
                 f"{int(r['n_above_sqrt_n'])}, of which in latents below 1% {int(r['n_above_sqrt_n_rare'])}; latents with such a value "
                 f"{int(r['latents_above_sqrt_n'])}, of which below 1% {int(r['latents_above_sqrt_n_rare'])}; largest |standardized "
                 f"held-out value| in latents below 1% {r['max_abs_z_rare']:.0f}, in the others {r['max_abs_z_common']:.0f}")
    sh = 100 * a["n_above_sqrt_n"] / a["n_outside"]
    L.append(f"  share of the held-out values outside the fitting range whose standardized value exceeds 62.3: "
             f"{sh.min():.0f} to {sh.max():.0f}% over the splits")
    full = [x for x in enzyme_mean_rows(e, post) if x["arm"] == "std_clip"][0]["d_top1"]
    part = {}
    for arm in ("std_clip_rare", "std_clip_common"):
        part[arm] = [x for x in enzyme_mean_rows(e, post) if x["arm"] == arm][0]["d_top1"]
        L.append(f"  share of the top-1 gain of full clipping reached by '{ENZ_NAME[arm]}': {100 * part[arm] / full:.0f}%")
    rest = full - sum(part.values())
    L.append(f"  the two restricted arms add up to {sum(part.values()):.2f} of {full:.2f} points; {rest:.2f} points "
             f"({100 * rest / full:.0f}%) appear only when both sets are clipped")
    x = pd.concat([e[e["pooling"] == "padded"], post[post["pooling"] == "padded"]])
    k = x.pivot(index="seed", columns="arm", values="top1").mul(x.groupby("seed")["n_test"].first(), axis=0).round()
    for seed in k.index:
        g = lambda arm: int(k.loc[seed, arm] - k.loc[seed, "std"])
        L.append(f"  split seed {seed}: held-out proteins gained by clipping the latents below 1% only {g('std_clip_rare'):+d}, "
                 f"the others only {g('std_clip_common'):+d}, all {g('std_clip'):+d}")
    return L


def describe(d: pd.DataFrame, title: str, n_latents: str) -> list[str]:
    one = d[d["arm"] == "std"].drop_duplicates("fold")
    L = ["", f"#### {title}",
         f"folds: {d['fold'].nunique()}; sequences: {int(one['n_test'].sum())}; "
         f"fitting sequences per fold: {int(one['n_train'].min())} to {int(one['n_train'].max())}",
         f"all {n_latents} latents, over folds: nonzero in fewer than 1% of the fitting sequences "
         f"{int(one['all_rare_lt1pct'].min())} to {int(one['all_rare_lt1pct'].max())}; nonzero in at most ten "
         f"{int(one['all_nonzero_le10'].min())} to {int(one['all_nonzero_le10'].max())}; never nonzero "
         f"{int(one['all_never_nonzero'].min())} to {int(one['all_never_nonzero'].max())}",
         f"published N with the highest validation accuracy, by fold: "
         f"{one.sort_values('fold')['n_best_val_published'].astype(int).tolist()}"]
    for r in summary(d):
        L += ["", f"== N = {r['N']} (median number of latents {r['n_latents_median']:.0f})",
              f"published mean test accuracy {hu(r['published'])}; re-run with the published scaling {hu(r['rerun'])}; "
              f"mean |difference| per fold {r['mean_abs_diff_to_published']:.2f}, largest {r['max_abs_diff_to_published']:.2f}",
              f"mean test AUROC with the published scaling {r['auroc_std']:.4f}",
              f"selected latents nonzero in fewer than 1% of the fitting sequences: median {r['selected_rare_median']:.0f}, "
              f"largest {r['selected_rare_max']}; nonzero in at most ten: largest {r['selected_le10_max']}; "
              f"smallest number of fitting sequences with a nonzero value {r['selected_min_nonzero']}",
              f"held-out values outside the fitting range: {r['clipped_values']} of {r['n_test']} sequences x latents "
              f"({100 * r['clipped_share']:.4f}%); largest |standardized held-out value| {r['max_abs_z_test']:.1f}",
              f"fits that reached 3,000 iterations: {r['not_converged']}"]
        for arm in ARMS:
            L.append(f"{arm}: mean test accuracy {r[arm + '_accuracy']:.2f}; {arm} - std: mean {r[arm + '_mean']:+.3f} points "
                     f"(range {r[arm + '_min']:+.2f} to {r[arm + '_max']:+.2f}; folds changed {r[arm + '_changed']} of "
                     f"{r['folds']}, higher in {r[arm + '_positive']}); AUROC {r[arm + '_auroc']:+.4f}")
    return L


def main() -> None:
    d18 = pd.read_csv(OUT / "audit6_np" / "probe_results.csv")
    # ids.csv lists the sequences of the published data set and is regenerated by
    # audit6_np_embed.py; counts.csv keeps the three counts so that this summary can be
    # rebuilt without it.
    p_ids, p_counts = OUT / "audit6_np" / "ids.csv", OUT / "audit6_np" / "counts.csv"
    if p_ids.exists():
        ids = pd.read_csv(p_ids)
        pd.DataFrame([dict(sequences=len(ids), positives=int((ids["label"] == 1).sum()),
                           negatives=int((ids["label"] == 0).sum()))]).to_csv(p_counts, index=False)
    c = pd.read_csv(p_counts).iloc[0]
    L = [f"sequences: {int(c['sequences'])}; positives {int(c['positives'])}; negatives {int(c['negatives'])}"]
    L += describe(d18, "InterPLM layer 18 (ESM-2 650M), L1 code", "10,240")
    p60 = OUT / "audit6_np" / "probe_results_l60.csv"
    if p60.exists():
        d60 = pd.read_csv(p60)
        L += describe(d60, "ESMC-6B layer 60, Top-k code", "16,384")
        L += ["", "#### Layer 60 with 540 latents minus layer 18 with 320 latents, test accuracy, paired over folds"]
        for r in comparison(d18, d60):
            L.append(f"{NAME.get(r['arm'], r['arm'])}: layer 18 {hu(r['l18'])}, layer 60 {hu(r['l60'])}, difference "
                     f"{r['diff']:+.2f} points (SD over folds {r['sd']:.2f}; layer 60 higher in {r['higher']} of 10 folds; "
                     f"paired t test p = {r['p_t']:.2f}, Wilcoxon p = {r['p_w']:.2f})"
                     + ("" if r["arm"] in ("published", "std") else
                        f"; change of the difference against the published scaling {r['change']:+.2f} "
                        f"(range {r['change_min']:+.2f} to {r['change_max']:+.2f}; lower in {r['change_lower']} of 10 folds)"))
        w18 = d18[d18["n_features"] == 1000].pivot(index="fold", columns="arm", values="test_accuracy")
        w60 = d60[d60["n_features"] == 1000].pivot(index="fold", columns="arm", values="test_accuracy")
        L += ["", "#### Layer 60 minus layer 18, both with 1,000 latents (not listed in the plan)"]
        for arm in ("std",) + ARMS:
            x = w60[arm] - w18[arm]
            L.append(f"{NAME[arm]}: layer 18 {w18[arm].mean():.2f}, layer 60 {w60[arm].mean():.2f}, difference "
                     f"{x.mean():+.2f} points (SD over folds {x.std(ddof=1):.2f}; layer 60 higher in "
                     f"{int((x > 0).sum())} of 10 folds; paired t test p = {ttest_1samp(x, 0.0).pvalue:.2f}, "
                     f"Wilcoxon p = {wilcoxon(x).pvalue:.2f})")
    # The preprint of the study selects 320 latents at the elbow of the curve of test accuracy
    # against N for the layer-18 classifier. The change from 320 to 1,000 latents is given here.
    L += ["", "#### Layer 18: test accuracy with 320 latents minus test accuracy with 1,000 latents, paired over folds"]
    w3 = d18[d18["n_features"] == 320].pivot(index="fold", columns="arm", values="test_accuracy")
    w1 = d18[d18["n_features"] == 1000].pivot(index="fold", columns="arm", values="test_accuracy")
    pub = d18[d18["arm"] == "std"].pivot(index="fold", columns="n_features", values="published_test_accuracy")
    x = pub[320] - pub[1000]
    L.append(f"published: {x.mean():+.2f} points (320 higher in {int((x > 0).sum())} of {len(x)} folds)")
    for arm in ("std",) + ARMS:
        x = w3[arm] - w1[arm]
        L.append(f"{NAME[arm]}: {x.mean():+.2f} points (range {x.min():+.2f} to {x.max():+.2f}; 320 higher in "
                 f"{int((x > 0).sum())} of {len(x)} folds)")
    pc0 = OUT / "audit6_np" / "converged_results.csv"
    if pc0.exists():
        c = pd.read_csv(pc0)
        c = c[c["layer"] == 18]
        for arm in ("std", "center"):
            x = (c[(c["n_features"] == 320) & (c["arm"] == arm)].set_index("fold")["test_accuracy"]
                 - c[(c["n_features"] == 1000) & (c["arm"] == arm)].set_index("fold")["test_accuracy"])
            L.append(f"{NAME[arm]}, solver tolerance 1e-8: {x.mean():+.2f} points (320 higher in {int((x > 0).sum())} of {len(x)} folds)")
    pp = OUT / "audit6_np" / "posthoc_results.csv"
    if pp.exists():
        L += ["", "#### Post hoc: one common divisor in place of per-latent standardization (audit6_np_posthoc.py)"]
        L += posthoc(pd.read_csv(pp))
    pc = OUT / "audit6_np" / "converged_results.csv"
    if pc.exists() and p60.exists():
        L += ["", "#### Solver tolerance 1e-8 in place of the default 1e-4 (audit6_np_converged.py)"]
        L += converged(pd.read_csv(pc), d18, d60)
    (OUT / "audit6_np_numbers.txt").write_text("\n".join(L).lstrip("\n") + "\n")
    pe = OUT / "audit6_enz" / "probe_results.csv"
    if pe.exists():
        E = ["#### Enzyme-function classifier on mean-pooled ESMC-6B layer-60 codes (audit6_enz_probe.py)"]
        log = OUT / "audit6_enz" / "fetch_log.txt"
        E += log.read_text().splitlines() if log.exists() else []
        E += ["published top-1 accuracy: binary 0.7885, standardized magnitudes 0.8337, both concatenated 0.8563 "
              "(4,868 proteins, 161 classes, 3,894 training and 974 test proteins)"]
        E += enzyme(pd.read_csv(pe))
        pp = OUT / "audit6_enz" / "probe_results_posthoc.csv"
        if pp.exists():
            E += ["", "#### Post hoc: clipping restricted by the frequency of the latent (audit6_enz_probe.py --posthoc)"]
            E += enzyme_posthoc(pd.read_csv(pe), pd.read_csv(pp))
        pcb, pex = OUT / "audit6_enz" / "probe_results_combined.csv", OUT / "audit6_enz" / "extreme_latents.csv"
        if pcb.exists() and len(pd.read_csv(pcb)) == 15:
            E += ["", "#### Second post hoc note: the concatenated input and the latents with extreme held-out values "
                      "(audit6_enz_probe.py --combined)"]
            E += enzyme_combined(pd.read_csv(pe), pd.read_csv(pcb), pd.read_csv(pex) if pex.exists() else None)
        (OUT / "audit6_enz_numbers.txt").write_text("\n".join(E) + "\n")
        print("\n".join(E))
    print("\n".join(L))


if __name__ == "__main__":
    main()
