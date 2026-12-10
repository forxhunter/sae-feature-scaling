#!/usr/bin/env python3
"""Summaries of the InterPLM replication (study15) and the further controls (study16).

Same conventions as summarize_study13: medians of per-assay paired differences, first minus
second, with 95% protein-bootstrap intervals and protein sign tests.

Writes outputs/study15_16_numbers.txt and outputs/study15_wide.csv, outputs/study16_wide.csv.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from summarize_study13 import contrast, fmt

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))
CONVS = ["z", "maxabs", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center",
         "nested", "sup1", "sup5", "binary"]


def load(name):
    f = O / f"{name}_long.csv"
    if f.exists():
        return pd.read_csv(f)
    return pd.concat([pd.read_csv(p) for p in sorted((O / name).glob("*.csv"))], ignore_index=True)


def main() -> None:
    out = []
    P = out.append
    d15 = load("study15")
    d15["key"] = d15.layer.astype(str) + "|" + d15.rep + "|" + d15.conv
    for metric in ("r2", "spearman"):
        w = d15.pivot_table(index="assay", columns="key", values=metric)
        w.to_csv(O / f"study15_wide_{metric}.csv")
        P(f"\n== InterPLM ESM-2 650M ({metric}), assays {len(w)}")
        for L in (18, 24, 30):
            g = d15[(d15.layer == L) & (d15.rep == "sae") & (d15.conv == "z")]
            P(f"-- layer {L}: live latents {g.d_live.median():,.0f}, rare {g.d_rare.median():,.0f}, "
              f"smallest SD {g.d_min_sd.median():.2e}, median SD {g.d_med_sd.median():.2e}")
            for c in CONVS:
                kk = lambda r: f"{L}|{r}|{c}"
                meds = "  ".join(f"{r} {w[kk(r)].median():+.4f}" for r in
                                 ("dense", "sae", "sae_topk", "rand_proj"))
                P(f"  {c:9s} {meds}")
                P(f"     dense - sae:        {fmt(contrast(w, kk('dense'), kk('sae')))}")
                P(f"     sae - sae_topk:     {fmt(contrast(w, kk('sae'), kk('sae_topk')))}")
                P(f"     dense - sae_topk:   {fmt(contrast(w, kk('dense'), kk('sae_topk')))}")
                P(f"     rand - sae:         {fmt(contrast(w, kk('rand_proj'), kk('sae')))}")
            if metric == "r2":
                for c in ("zclip", "zclip_rare", "zclip_common"):
                    P(f"  sae {c} minus z: " +
                      fmt(contrast(w, f"{L}|sae|{c}", f"{L}|sae|z")))
                # Top-64 cut of the released L1 code (E8 of prereg_round4.md): how much of the
                # effect of z-scoring is left once the weakly active latents are cut.
                for c in ("zclip", "nested", "center"):
                    P(f"  sae_topk {c} minus z: " +
                      fmt(contrast(w, f"{L}|sae_topk|{c}", f"{L}|sae_topk|z")))
                g = pd.DataFrame({"full": w[f"{L}|dense|z"] - w[f"{L}|sae|z"],
                                  "cut": w[f"{L}|dense|z"] - w[f"{L}|sae_topk|z"]})
                P("  gap to dense under z, full code minus cut code: " + fmt(contrast(g, "full", "cut")))
                for r in ("sae", "sae_topk"):
                    g = d15[(d15.layer == L) & (d15.rep == r) & (d15.conv == "z")]
                    P(f"  {r} diagnostics (median over assays): live {g.d_live.median():,.0f}, "
                      f"rare {g.d_rare.median():,.0f}, smallest SD {g.d_min_sd.median():.2e}, "
                      f"median SD {g.d_med_sd.median():.2e}, largest |z| in test "
                      f"{g.max_test_z.median():,.0f}, share of test entries with |z| > 100 "
                      f"{g.frac_test_over100.median():.2e}")

    d16 = load("study16")
    w16 = d16[d16.rep != "mechanism"].assign(
        key=lambda x: x.rep + "|" + x.conv + "|" + x.fold_seed.astype(str)).pivot_table(
        index="assay", columns="key", values="r2")
    w16.to_csv(O / "study16_wide.csv")
    w13 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    k13 = lambda r, c, s=11: f"{r}|{c}|random|{s}"
    j = w13.join(w16, how="inner")
    P(f"\n== Controls (study16), assays {len(j)}")
    for which in ("all", "rare"):
        P(f"  test-only clipping ({which}) minus z: " +
          fmt(contrast(j, f"preact|testclip_{which}|11", k13("preact", "z"))))
    for s in (11, 12, 13):
        for c in ("z", "floor0.25", "center", "nested"):
            src = (lambda r: k13(r, c, s)) if s == 11 else None
            zs = k13("zscored", c, 11) if s == 11 else f"zscored|{c}|{s}"
            rp = k13("rand_proj", c, 11) if s == 11 else f"rand_proj|{c}|{s}"
            pre, tk = k13("preact", c, s), k13("topk", c, s)
            enc = (j[zs] - j[pre]).median()
            tkc = (j[pre] - j[tk]).median()
            rl = (j[rp] - j[pre]).median()
            P(f"  fold seed {s} {c:9s} encoding {enc:+.4f}  Top-k {tkc:+.4f}  random-pre {rl:+.4f}")
    for arm, base in (("global_thresh_fold", "global_thresh"), ("pca_64_fold", "pca_64")):
        for c in ("z", "floor0.25", "center"):
            P(f"  Top-k - {arm} ({c}): " + fmt(contrast(j, k13("topk", c), f"{arm}|{c}|11")) +
              f"   [all-row version: {contrast(j, k13('topk', c), k13(base, c))['med']:+.4f}]")
    for arm in ("random_k_wide", "fixed64_wide"):
        for c in ("z", "floor0.25", "center"):
            e = d16[(d16.rep == arm) & (d16.conv == c)].edge.mean()
            P(f"  Top-k - {arm} ({c}): " + fmt(contrast(j, k13("topk", c), f"{arm}|{c}|11")) +
              f"  edge share {e:.3f}")
    for arm in ("global_thresh_fold", "pca_64_fold"):
        e = d16[d16.rep == arm].edge.mean()
        P(f"  {arm} edge share {e:.3f}")
    mech = d16[d16.rep == "mechanism"].set_index("assay")
    P("\n== Mechanism (fold 0, z-scored pre-Top-k code, entries with |value| > 100)")
    P(f"  assays with any such entry: {(mech.n_big > 0).sum()} of {len(mech)}; "
      f"median count {mech.n_big.median():.0f}")
    g = mech[mech.n_big > 0]
    P(f"  share from rare columns: median {g.share_big_rare.median():.3f}, min {g.share_big_rare.min():.3f}")
    P(f"  test / largest training value: median {g.median_ratio_big.median():.3g}; "
      f"share of entries above the training maximum: median {g.share_big_ratio_gt1.median():.3f}")
    P(f"  training support of the column (fitting rows): median {g.median_support_big.median():.1f}")
    gain = (w13[k13("preact", "zclip_rare")] - w13[k13("preact", "z")]).reindex(mech.index)
    for col in ("n_rare", "n_big", "median_ratio_big"):
        t = stats.spearmanr(mech[col], gain, nan_policy="omit")
        P(f"  clipping gain vs {col}: rho {t.statistic:+.3f} p={t.pvalue:.3g}")
    syn = pd.read_csv(O / "synthetic_demo.csv").median()
    P("\n== Synthetic demonstration (median over 20 data sets)")
    for c in ("z", "floor0.25", "center", "zclip"):
        P(f"  {c:9s} dense {syn[f'dense|{c}']:+.3f} wide {syn[f'wide|{c}']:+.3f} "
          f"wide+Top-k {syn[f'wide_topk|{c}']:+.3f}  Top-k cost "
          f"{syn[f'wide|{c}'] - syn[f'wide_topk|{c}']:+.3f}")
    P(f"  rare units (median) {syn['rare_units']:.0f}")
    text = "\n".join(out)
    (O / "study15_16_numbers.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
