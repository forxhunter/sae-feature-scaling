#!/usr/bin/env python3
"""Numbers of the round-3 runs (studies 21 to 24 and the re-run of the ranking analysis).

Each section is printed if its outputs exist. Statistics are those of the main analysis:
median paired difference over assays, 95% protein-cluster bootstrap interval, sign test
over proteins (summarize_study13.contrast); equivalence by the 90% interval against the
margin of study8_equivalence.derive_margin.

Output: outputs/round3_numbers.txt and outputs/round3_*.csv (wide tables used by the tables)
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inference_revision import holm
from study8_equivalence import derive_margin
from summarize_study13 import contrast, k

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
lines: list[str] = []
tests: list[tuple[str, float]] = []
STRICT = "position_strict"


def P(s=""):
    print(s)
    lines.append(s)


def fmt(r):
    return (f"{r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] assays {r['ahead']}/{r['n']} "
            f"proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")


def show(name, w, a, b, test=None):
    r = contrast(w, a, b)
    P(f"  {name}: {fmt(r)}")
    if test:
        tests.append((test, r["p"]))
    return r


def equiv(name, w, a, b, margin):
    r = contrast(w, a, b, 0.90)
    inside = r["lo"] > -margin and r["hi"] < margin
    P(f"  {name}: median {r['med']:+.3f}, 90% interval [{r['lo']:+.3f}, {r['hi']:+.3f}], "
      f"{'inside' if inside else 'not inside'} the margin {margin:.3f}")
    # Sensitivity to the margin (ESI Section S4): the margin without the receptor-binding-
    # domain library, and the one-sided statement that b is not worse than a by the margin.
    alt = alt_margin()
    P(f"      four decimals [{r['lo']:+.4f}, {r['hi']:+.4f}]; smallest margin for equivalence "
      f"{max(-r['lo'], r['hi']):.4f}; at the margin {alt:.4f}: two-sided "
      f"{'inside' if (r['lo'] > -alt and r['hi'] < alt) else 'not inside'}, upper end "
      f"{'below' if r['hi'] < alt else 'not below'} the margin")
    return r


def one_family():
    """Holm correction over the tests of both families together, to show whether keeping
    two families changes a decision."""
    from analyze_inference_revision import holm
    a = pd.read_csv(O / "study13_family.csv")
    b = pd.read_csv(O / "round3_tests.csv")
    p = np.r_[a.p_protein.values, b.p.values]
    sep = np.r_[a.holm.values, b.p_holm.values] < 0.05
    one = holm(p) < 0.05
    P("\n== One Holm family of all tests")
    P(f"tests {len(p)} ({len(a)} and {len(b)}); rejected at 0.05 with two families "
      f"{int(sep.sum())}, with one family {int(one.sum())}; decisions that differ "
      f"{int((sep != one).sum())}")


def alt_margin():
    """The margin of study8_equivalence.derive_margin with the receptor-binding-domain
    library left out (median over the remaining six pairs)."""
    q = pd.read_csv(O / "prediction_quality.csv")
    piv = q.pivot_table(index=["dataset", "objective"], columns="representation", values="test_r2")
    d = (piv["dense_l60"] - piv["dense"]).abs()
    return float(d[d.index.get_level_values(0) != "rbd"].median())


def med(w, col):
    return f"{w[col].median():+.3f}"


def wide(d, cols, value="r2"):
    d = d.copy()
    d["key"] = d[cols].astype(str).agg("|".join, axis=1)
    return d.pivot_table(index="assay", columns="key", values=value)


def load(name):
    files = sorted((O / name).glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def e1(margin):
    d = load("study21")
    if d is None:
        return
    w = wide(d, ["layer", "rep", "conv", "scheme", "fold_seed"])
    ws = wide(d, ["layer", "rep", "conv", "scheme", "fold_seed"], "spearman")
    w.to_csv(O / "round3_study21_wide_r2.csv")
    w15 = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    P(f"\n== E1. InterPLM L1 codes, positions held out (site-disjoint validation); assays {len(w)}")
    base = f"0|site_aa|nested|{STRICT}|0"
    P(f"site plus amino-acid baseline, selected convention: median R2 {med(w, base)}")
    for L in (18, 24, 30):
        c = lambda rep, conv: f"{L}|{rep}|{conv}|{STRICT}|0"
        P(f"layer {L}: median R2  dense z {med(w, c('dense', 'z'))} centring {med(w, c('dense', 'center'))} "
          f"selected {med(w, c('dense', 'nested'))} | L1 code z {med(w, c('sae', 'z'))} centring "
          f"{med(w, c('sae', 'center'))} selected {med(w, c('sae', 'nested'))} clipped "
          f"{med(w, c('sae', 'zclip'))} | random projection selected {med(w, c('rand_proj', 'nested'))}")
        P(f"layer {L}: median Spearman  dense z {med(ws, c('dense', 'z'))} selected "
          f"{med(ws, c('dense', 'nested'))} | L1 code z {med(ws, c('sae', 'z'))} selected "
          f"{med(ws, c('sae', 'nested'))}")
        show(f"layer {L} dense - L1 code, z-scoring", w, c("dense", "z"), c("sae", "z"),
             f"E1 L1 layer {L}: dense ahead of L1 code under z, positions held out")
        show(f"layer {L} dense - L1 code, centring", w, c("dense", "center"), c("sae", "center"))
        show(f"layer {L} dense - L1 code, selected", w, c("dense", "nested"), c("sae", "nested"))
        show(f"layer {L} dense - L1 code, z-scoring, Spearman", ws, c("dense", "z"), c("sae", "z"))
        show(f"layer {L} dense - L1 code, selected, Spearman", ws, c("dense", "nested"), c("sae", "nested"))
        show(f"layer {L} L1 code: clipped - z", w, c("sae", "zclip"), c("sae", "z"))
        show(f"layer {L} L1 code: rare columns clipped - z", w, c("sae", "zclip_rare"), c("sae", "z"))
        show(f"layer {L} L1 code: selected - z", w, c("sae", "nested"), c("sae", "z"))
        show(f"layer {L} dense selected - site and amino-acid baseline", w, c("dense", "nested"), base)
        show(f"layer {L} random projection - L1 code, selected", w, c("rand_proj", "nested"), c("sae", "nested"))
    P("\n== E1. InterPLM L1 codes, random folds, three permutations: median gap dense - L1 code")
    for L in (18, 24, 30):
        out = []
        for conv in ("z", "nested"):
            g = {11: (w15[f"{L}|dense|{conv}"] - w15[f"{L}|sae|{conv}"]).median()}
            for s in (12, 13):
                g[s] = (w[f"{L}|dense|{conv}|random|{s}"] - w[f"{L}|sae|{conv}|random|{s}"]).median()
            out.append(f"{'z-scoring' if conv == 'z' else 'selected'} "
                       + ", ".join(f"seed {s} {v:+.3f}" for s, v in g.items())
                       + f" (range {max(g.values()) - min(g.values()):.3f})")
        P(f"layer {L}: " + "; ".join(out))


def e2(margin):
    d = load("study22")
    if d is None:
        return
    w = wide(d, ["layer", "rep", "conv", "scheme"])
    ws = wide(d, ["layer", "rep", "conv", "scheme"], "spearman")
    w.to_csv(O / "round3_study22_wide_r2.csv")
    c = lambda L, rep, conv, sch="random": f"{L}|{rep}|{conv}|{sch}"
    P(f"\n== E2. Blocks 20, 40, 70, random folds, all conventions; assays {len(w)}")
    for L in (20, 40, 70):
        P(f"block {L}: median R2 Top-k code by convention: "
          + " ".join(f"{cv} {med(w, c(L, 'topk', cv))}" for cv in
                     ("z", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
                      "sup1", "sup5", "maxabs", "binary", "nested")))
        P(f"block {L}: median gap dense - Top-k by convention: "
          + " ".join(f"{cv} {(w[c(L, 'dense', cv)] - w[c(L, 'topk', cv)]).median():+.3f}" for cv in
                     ("z", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
                      "maxabs", "nested")))
        show(f"block {L} Top-k code: clipped - z", w, c(L, "topk", "zclip"), c(L, "topk", "z"),
             f"E2 block {L}: clipping changes the Top-k code")
        show(f"block {L} Top-k code: rare columns clipped - z", w, c(L, "topk", "zclip_rare"), c(L, "topk", "z"))
        show(f"block {L} Top-k code: selected - z", w, c(L, "topk", "nested"), c(L, "topk", "z"))
        show(f"block {L} Top-k code: max-abs - z", w, c(L, "topk", "maxabs"), c(L, "topk", "z"))
        show(f"block {L} pre-Top-k code: clipped - z", w, c(L, "preact", "zclip"), c(L, "preact", "z"))
        show(f"block {L} pre-Top-k code: rare columns clipped - z", w, c(L, "preact", "zclip_rare"), c(L, "preact", "z"),
             f"E2 block {L}: clipping rare latents raises the pre-Top-k code")
        show(f"block {L} pre-Top-k code: common columns clipped - z", w, c(L, "preact", "zclip_common"), c(L, "preact", "z"))
        show(f"block {L} pre-Top-k code: selected - z", w, c(L, "preact", "nested"), c(L, "preact", "z"))
        equiv(f"block {L} dense - pre-Top-k, selected", w, c(L, "dense", "nested"), c(L, "preact", "nested"), margin)
        equiv(f"block {L} dense - pre-Top-k, centring", w, c(L, "dense", "center"), c(L, "preact", "center"), margin)
        equiv(f"block {L} standardized input - pre-Top-k, selected", w, c(L, "zscored", "nested"), c(L, "preact", "nested"), margin)
        show(f"block {L} dense - Top-k, selected", w, c(L, "dense", "nested"), c(L, "topk", "nested"))
        leads = []
        for s in range(5):
            rp = "rand_proj" if s == 0 else f"rand_proj_s{s}"
            leads.append((w[c(L, rp, "nested")] - w[c(L, "preact", "nested")]).median())
        P(f"  block {L} random projection - pre-Top-k, selected, five draws: "
          + ", ".join(f"{v:+.3f}" for v in leads))
        show(f"block {L} random projection (first draw) - pre-Top-k, selected", w,
             c(L, "rand_proj", "nested"), c(L, "preact", "nested"))
    P("\n== E2. Positions held out (site-disjoint validation), blocks 20, 40, 60, 70")
    P(f"site plus amino-acid baseline, selected: median R2 {med(w, c(0, 'site_aa', 'nested', STRICT))}")
    for L in (20, 40, 60, 70):
        for cv in ("z", "center", "nested"):
            P(f"block {L} {cv}: median R2 " + " ".join(
                f"{rep} {med(w, c(L, rep, cv, STRICT))}" for rep in ("dense", "zscored", "rand_proj", "preact", "topk"))
              + " | Spearman " + " ".join(
                f"{rep} {med(ws, c(L, rep, cv, STRICT))}" for rep in ("dense", "preact", "topk")))
            show(f"block {L} {cv} encoding step (standardized input - pre-Top-k)", w,
                 c(L, "zscored", cv, STRICT), c(L, "preact", cv, STRICT),
                 f"E2 block {L}: apparent encoding loss under z, positions held out" if cv == "z" else None)
            show(f"block {L} {cv} Top-k step (pre-Top-k - Top-k)", w, c(L, "preact", cv, STRICT), c(L, "topk", cv, STRICT))
            show(f"block {L} {cv} dense - Top-k", w, c(L, "dense", cv, STRICT), c(L, "topk", cv, STRICT))
            show(f"block {L} {cv} encoding step, Spearman", ws, c(L, "zscored", cv, STRICT), c(L, "preact", cv, STRICT))
            show(f"block {L} {cv} Top-k step, Spearman", ws, c(L, "preact", cv, STRICT), c(L, "topk", cv, STRICT))
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    P("\n== E2. Block 60: validation block in store order (study13) against site-disjoint")
    for rep in ("dense", "zscored", "preact", "topk"):
        for cv in ("z", "center", "nested"):
            old, new = w13[k(rep, cv, "position")], w[c(60, rep, cv, STRICT)]
            P(f"  {rep} {cv}: median {old.median():+.3f} (store order) {new.median():+.3f} (site-disjoint); "
              f"median paired change {(new - old).median():+.4f}, median |change| "
              f"{(new - old).abs().median():.3f}, largest |change| {(new - old).abs().max():.3f}")
    arms = [(rep, cv) for rep in ("dense", "zscored", "preact", "topk") for cv in ("z", "center", "nested")]
    chg = pd.DataFrame({f"{r}|{cv}": (w[c(60, r, cv, STRICT)] - w13[k(r, cv, "position")]).abs() for r, cv in arms})
    P(f"  assays in which all twelve arms are identical in the two designs: {int((chg.max(1) < 1e-6).sum())} of {len(chg)}; "
      f"median |change| per arm between {chg.median().min():.3f} and {chg.median().max():.3f}; "
      f"largest shift of a median of levels {max(abs(w[c(60, r, cv, STRICT)].median() - w13[k(r, cv, 'position')].median()) for r, cv in arms):.3f}")
    for name, a, b in (("encoding step", "zscored", "preact"), ("Top-k step", "preact", "topk"), ("dense - Top-k", "dense", "topk")):
        for cv in ("z", "center", "nested"):
            old = (w13[k(a, cv, "position")] - w13[k(b, cv, "position")]).median()
            new = (w[c(60, a, cv, STRICT)] - w[c(60, b, cv, STRICT)]).median()
            P(f"  {name}, {cv}: {old:+.3f} (store order) {new:+.3f} (site-disjoint)")


def e4(margin):
    d = load("study23")
    if d is None:
        return
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    f = d[d.kind == "fixed"]
    wf = f.assign(key=f.k.astype(str) + "|" + f.conv).pivot_table(index="assay", columns="key", values="r2")
    nk = d[d.kind == "nested_k"]
    wn = nk.pivot_table(index="assay", columns="conv", values="r2")
    wn.columns = [f"nested_k|{c}" for c in wn.columns]
    w = wf.join(wn).join(w13)
    w.to_csv(O / "round3_study23_wide_r2.csv")
    ks = sorted(f.k.unique())
    convs = ["z", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center", "nested"]
    P(f"\n== E4. Block 60, median R2 by k and convention; assays {len(w)}")
    for cv in convs:
        meds = {kk: w[f"{kk}|{cv}"].median() for kk in ks}
        best = max(meds, key=meds.get)
        P(f"{cv}: " + " ".join(f"k={kk} {v:+.3f}" for kk, v in meds.items()) + f" | largest at k={best}")
    P("\n== E4. k selected on validation inside each fold")
    for cv in convs:
        picks = Counter()
        for s in nk[nk.conv == cv].picks:
            picks.update(int(x.split("|")[0]) for x in s.split(";"))
        tot = sum(picks.values())
        big = sum(v for kk, v in picks.items() if kk >= 1024)
        P(f"{cv}: median R2 {wn[f'nested_k|{cv}'].median():+.3f}; selected k (share of folds): "
          + " ".join(f"{kk}: {v / tot:.2f}" for kk, v in sorted(picks.items()))
          + f" | k >= 1,024 in {big / tot:.2f} of folds")
        mid = sum(v for kk, v in picks.items() if 128 <= kk <= 512)
        P(f"{cv}: selected k at least 1,024 in {100 * big / tot:.0f}% of folds, between 128 and 512 in "
          f"{100 * mid / tot:.0f}%, below 1,024 in {100 * (tot - big) / tot:.0f}%")
    for cv in convs:
        if cv in ("z", "nested"):
            continue
        a, b = w[f"1024|{cv}"].median(), w[f"16384|{cv}"].median()
        P(f"{cv}: median R2 at k=1,024 {a:.3f}, full code {b:.3f}, largest |difference| among "
          f"k >= 1,024 {max(abs(w[f'{kk}|{cv}'].median() - a) for kk in (2048, 4096, 16384)):.3f}; "
          f"smallest median at k >= 64 minus the median at k=64 "
          f"{min(w[f'{kk}|{cv}'].median() for kk in ks if kk >= 64) - w[f'64|{cv}'].median():+.3f}")
    for ref, name in ((k("dense", "nested"), "dense input"), (k("preact", "nested"), "full pre-Top-k code"),
                      (k("topk", "nested"), "released k = 64 code")):
        show(f"nested k and convention - {name} (selected)", w, "nested_k|nested", ref,
             f"E4: nested-k code against {name}")
        equiv(f"nested k and convention - {name} (selected), equivalence", w, "nested_k|nested", ref, margin)
    for cv in ("floor0.25", "center"):
        show(f"nested k - full pre-Top-k code, {cv}", w, f"nested_k|{cv}", k("preact", cv))
        show(f"nested k - dense input, {cv}", w, f"nested_k|{cv}", k("dense", cv))
    show("nested k - full pre-Top-k code, z-scoring", w, "nested_k|z", k("preact", "z"))
    show("nested k - dense input, z-scoring", w, "nested_k|z", k("dense", "z"))


def e7(margin):
    d = load("study24")
    if d is None:
        return
    w = wide(d, ["layer", "rep", "conv", "scheme"])
    ws = wide(d, ["layer", "rep", "conv", "scheme"], "spearman")
    w.to_csv(O / "round3_study24_wide_r2.csv")
    c = lambda L, rep, conv, sch="random": f"{L}|{rep}|{conv}|{sch}"
    P(f"\n== E7. InterProt Top-k SAEs (k = 128, 4,096 latents) on ESM-2 650M")
    for L in sorted(d.layer.unique()):
        g = d[(d.layer == L) & (d.scheme == "random") & (d.conv == "z")]
        n = int(w[c(L, "dense", "z")].notna().sum())
        P(f"layer {L}: assays {n}; pre-Top-k code live {g[g.rep == 'preact'].d_live.median():.0f}, rare "
          f"{g[g.rep == 'preact'].d_rare.median():.0f}; Top-k code live {g[g.rep == 'topk'].d_live.median():.0f}, "
          f"rare {g[g.rep == 'topk'].d_rare.median():.0f}; largest standardized test value, median: "
          + " ".join(f"{rep} {g[g.rep == rep].max_test_z.median():.0f}" for rep in ("dense", "preact", "topk")))
        for rep in ("dense", "preact", "topk"):
            P(f"layer {L} {rep}: median R2 " + " ".join(
                f"{cv} {med(w, c(L, rep, cv))}" for cv in ("z", "zclip", "floor0.25", "center", "maxabs", "nested")))
        for cv in ("z", "nested", "center"):
            gz = w[c(L, "dense", cv)] - w[c(L, "topk", cv)]
            show(f"layer {L} dense - Top-k, {cv}", w, c(L, "dense", cv), c(L, "topk", cv),
                 f"E7 layer {L}: dense ahead of the InterProt Top-k code, {cv}" if cv == "nested" else None)
            show(f"layer {L} dense - pre-Top-k, {cv}", w, c(L, "dense", cv), c(L, "preact", cv))
            show(f"layer {L} pre-Top-k - Top-k, {cv}", w, c(L, "preact", cv), c(L, "topk", cv))
        gz = (w[c(L, "dense", "z")] - w[c(L, "topk", "z")]).median()
        gs = (w[c(L, "dense", "nested")] - w[c(L, "topk", "nested")]).median()
        P(f"  layer {L} Top-k gap z {gz:+.3f} -> selected {gs:+.3f}; change {gz - gs:+.3f}; "
          f"share removed {1 - gs / gz:.2f}")
        show(f"layer {L} Top-k code: clipped - z", w, c(L, "topk", "zclip"), c(L, "topk", "z"),
             f"E7 layer {L}: clipping changes the InterProt Top-k code")
        show(f"layer {L} Top-k code: rare columns clipped - z", w, c(L, "topk", "zclip_rare"), c(L, "topk", "z"))
        show(f"layer {L} Top-k code: selected - z", w, c(L, "topk", "nested"), c(L, "topk", "z"))
        show(f"layer {L} pre-Top-k code: rare columns clipped - z", w, c(L, "preact", "zclip_rare"), c(L, "preact", "z"))
        show(f"layer {L} pre-Top-k code: common columns clipped - z", w, c(L, "preact", "zclip_common"), c(L, "preact", "z"))
        show(f"layer {L} pre-Top-k code: selected - z", w, c(L, "preact", "nested"), c(L, "preact", "z"))
        equiv(f"layer {L} dense - pre-Top-k, selected", w, c(L, "dense", "nested"), c(L, "preact", "nested"), margin)
        for cv in ("z", "center", "nested"):
            P(f"layer {L} positions held out, {cv}: median R2 " + " ".join(
                f"{rep} {med(w, c(L, rep, cv, STRICT))}" for rep in ("dense", "preact", "topk")))
            show(f"layer {L} positions held out, {cv}: dense - Top-k", w, c(L, "dense", cv, STRICT), c(L, "topk", cv, STRICT))
            show(f"layer {L} positions held out, {cv}: dense - pre-Top-k", w, c(L, "dense", cv, STRICT), c(L, "preact", cv, STRICT))


def e6():
    ref = O / "statistics_primary.csv"
    found = False
    for name, tag in (("z-scoring", "z"), ("centring", "center"), ("25% floor", "floor025")):
        D = HERE / f"outputs_s9_{tag}"
        if not (D / "statistics_primary.csv").exists():
            continue
        if not found:
            P("\n== E6. Two-objective ranking analysis under three scaling conventions")
            found = True
        s = pd.read_csv(D / "statistics_primary.csv")
        ms = pd.read_csv(D / "model_selection.csv")
        fg = pd.read_csv(D / "feature_groups.csv")
        ep = pd.read_csv(D / "split_level_endpoints.csv")
        a = ms[ms.method == "sae_featureboost"]
        alphas = pd.concat([a.alpha_obj1, a.alpha_obj2])
        edge = float(((alphas == alphas.min()) | (alphas == alphas.max())).mean()) if alphas.nunique() > 1 else np.nan
        lo, hi = 1e-2, 1e5
        edge = float(((alphas <= lo) | (alphas >= hi)).mean())
        P(f"{name}: share of selected ridge penalties at an end of the grid {edge:.3f} "
          f"(low end {float((alphas <= lo).mean()):.3f}, high end {float((alphas >= hi).mean()):.3f})")
        for _, r in s.iterrows():
            P(f"  {name} {r.dataset}: objective-only {r.mean_baseline:.3f}, SAE-FeatureBoost {r.mean_method:.3f}, "
              f"difference {r.mean_difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], tied splits "
              f"{int(r.n_seeds_tied)}, exact p {r.p_exact:.3f}, Holm p {r.p_holm:.3f}")
        g = fg[(fg.representation == "sae") & (fg.tau_quantile == 0.90)].groupby("dataset")
        P(f"  {name} group sizes at the 0.90 quantile (mean over splits): " + "; ".join(
            f"{ds} shared-positive {x.n_shared_positive.mean():.1f}, antagonistic {x.n_antagonistic.mean():.1f}, "
            f"live {x.n_features.mean():.1f}" for ds, x in g))
        P(f"  {name} selected weights of SAE-FeatureBoost: lambda_SP = 0 in {float((a.lambda_sp == 0).mean()):.2f} "
          f"of splits, lambda_A = 0 in {float((a.lambda_a == 0).mean()):.2f}")
        if tag == "z" and ref.exists():
            r0 = pd.read_csv(ref)
            m = s.merge(r0, on="dataset", suffixes=("", "_ref"))
            dev = float(np.abs(m.mean_difference - m.mean_difference_ref).max())
            e0 = pd.read_csv(O / "split_level_endpoints.csv")
            key = ["dataset", "seed", "method"]
            mm = ep.merge(e0, on=key, suffixes=("", "_ref"))
            col = "joint_precision_at_24"
            same = float((mm[col] == mm[col + "_ref"]).mean()) if col in mm else np.nan
            P(f"  reproduction of the reported run: largest |difference in the primary mean difference| "
              f"{dev:.4f}; share of split-level primary endpoints identical {same:.4f} ({len(mm)} rows)")


def main() -> None:
    margin = derive_margin(O)
    P(f"equivalence margin {margin:.4f}")
    for fn in (e1, e2, e4, e7):
        fn(margin)
    e6()
    if tests:
        P("\n== Second family of tests (added in revision), Holm correction within the family")
        adj = holm([p for _, p in tests])
        for (name, p), q in zip(tests, adj):
            P(f"  {name}: p={p:.1e} Holm p={q:.1e}")
        pd.DataFrame([dict(test=name, p=p, p_holm=q) for (name, p), q in zip(tests, adj)]).to_csv(
            O / "round3_tests.csv", index=False)
    one_family()
    (O / "round3_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
