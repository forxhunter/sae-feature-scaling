#!/usr/bin/env python3
"""Every number of the revised manuscript that comes from study13 and study14.

Conventions: a "gap" or "cost" is the median over assays of a paired per-assay difference,
first-named minus second-named, in held-out R^2 (and separately in Spearman rho). Intervals
are 95% (or 90% for equivalence) percentile bootstraps of that median over 10,000 protein
resamples, seed 0. Sign tests are exact, two-sided, over proteins after averaging within
protein. The confirmatory family (FAMILY) holds the tests behind every claim in the abstract
and is corrected with Holm's step-down procedure.

Writes outputs/study13_wide_r2.csv, outputs/study13_wide_rho.csv, outputs/study13_family.csv,
outputs/study13_numbers.txt (human-readable, the source for the manuscript text).
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inference_revision import by_protein, clustered_median_ci, holm, protein_of, sign_p

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))
CONVS = ["z", "zclip", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center", "sup1",
         "sup5", "maxabs", "binary", "nested"]
BOUNDED = [c for c in CONVS if c != "z"]


def load():
    if (O / "study13_long.csv").exists():
        d = pd.read_csv(O / "study13_long.csv")
    else:
        d = pd.concat([pd.read_csv(p) for p in sorted((O / "study13").glob("*.csv"))],
                      ignore_index=True)
    d["key"] = d.rep + "|" + d.conv + "|" + d.scheme + "|" + d.fold_seed.astype(str)
    wr = d.pivot_table(index="assay", columns="key", values="r2")
    ws = d.pivot_table(index="assay", columns="key", values="spearman")
    return d, wr, ws


def k(rep, conv, scheme="random", seed=11):
    return f"{rep}|{conv}|{scheme}|{seed}"


def contrast(w, a, b, level=0.95):
    x = (w[a] - w[b]).dropna()
    g = [protein_of(i) for i in x.index]
    lo, hi = clustered_median_ci(x.values, g, level)
    wp, n_p, p = sign_p(by_protein(x.index, x.values).values)
    return dict(med=float(x.median()), lo=lo, hi=hi, ahead=int((x > 0).sum()), n=len(x),
                wp=wp, np_=n_p, p=p)


def fmt(r):
    return (f"{r['med']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] assays {r['ahead']}/{r['n']} "
            f"proteins {r['wp']}/{r['np_']} p={r['p']:.2e}")


def main() -> None:
    d, wr, ws = load()
    wr.to_csv(O / "study13_wide_r2.csv")
    ws.to_csv(O / "study13_wide_rho.csv")
    out = []
    P = out.append
    P(f"assays: {len(wr)}")

    for name, w in (("R2", wr), ("Spearman", ws)):
        P(f"\n== Median {name}, random folds, fold seed 11")
        reps = ["site_aa", "dense", "zscored", "rand_proj", "rand_proj_nobias", "preact", "topk"]
        for c in CONVS:
            vals = [w.get(k(r, c), pd.Series(dtype=float)).median() for r in reps]
            P(f"{c:10s} " + "  ".join(f"{r} {v:+.4f}" for r, v in zip(reps, vals)))
        P(f"\n== Contrasts ({name}), random folds")
        for c in CONVS:
            P(f"-- {c}")
            P("  encode (zscored - preact):     " + fmt(contrast(w, k("zscored", c), k("preact", c))))
            P("  Top-k step (preact - topk):    " + fmt(contrast(w, k("preact", c), k("topk", c))))
            P("  dense - topk:                  " + fmt(contrast(w, k("dense", c), k("topk", c))))
            P("  dense - preact:                " + fmt(contrast(w, k("dense", c), k("preact", c))))
            P("  rand_proj - preact:            " + fmt(contrast(w, k("rand_proj", c), k("preact", c))))
            P("  dense - rand_proj:             " + fmt(contrast(w, k("dense", c), k("rand_proj", c))))
            P("  dense - site_aa:               " + fmt(contrast(w, k("dense", c), k("site_aa", c)))
              if k("site_aa", c) in w else "  (no site_aa)")
            if c != "z":
                P("  dense(c) - dense(z):           " + fmt(contrast(w, k("dense", c), k("dense", "z"))))

    w = wr
    P("\n== Clipping restricted to rare / common columns (pre-Top-k code, R2)")
    for c in ("zclip", "zclip_rare", "zclip_common"):
        P(f"  {c:13s} median {w[k('preact', c)].median():+.4f}   minus z: " +
          fmt(contrast(w, k("preact", c), k("preact", "z"))))
    P("\n== Precision and small activations (pre-Top-k code, R2)")
    for rep in ("preact_perturbed", "preact_thr"):
        for c in ("z", "floor0.25"):
            P(f"  {rep} {c}: median {w[k(rep, c)].median():+.4f}; minus preact: " +
              fmt(contrast(w, k(rep, c), k("preact", c))))
    ov = d[(d.rep == "precision")].set_index("assay").r2
    P(f"  rare latents with identical support after float16-scale perturbation: median "
      f"{ov.median():.4f}, min {ov.min():.4f}")

    P("\n== Mechanism, per assay (z-scored pre-Top-k code)")
    zz = d[(d.rep == "preact") & (d.conv == "z") & (d.scheme == "random") & (d.fold_seed == 11)]
    zz = zz.set_index("assay")
    loss = (w[k("preact", "zclip")] - w[k("preact", "z")]).reindex(zz.index)
    from scipy import stats
    for col in ("max_test_z", "frac_test_over100"):
        t = stats.spearmanr(zz[col], loss)
        P(f"  R2 recovered by clipping vs {col}: rho {t.statistic:+.3f} p={t.pvalue:.2e}; "
          f"median {col} {zz[col].median():.4g}")

    P("\n== Random-projection draws (pre-Top-k vs random projection, R2)")
    for c in ("z", "floor0.25", "center", "nested"):
        meds = [contrast(w, k(r, c), k("preact", c))["med"] for r in
                ["rand_proj"] + [f"rand_proj_s{s}" for s in range(1, 5)]]
        P(f"  {c:9s} rand - preact over 5 draws: " + ", ".join(f"{m:+.4f}" for m in meds) +
          f"  (range {min(meds):+.4f} to {max(meds):+.4f})")
        P(f"  {c:9s} untrained without b_dec - preact: " +
          fmt(contrast(w, k("rand_proj_nobias", c), k("preact", c))))

    P("\n== Fold permutations (seeds 11, 12, 13), R2")
    for c in ("z", "floor0.25", "center", "nested"):
        for a, b in (("dense", "topk"), ("dense", "preact"), ("preact", "topk")):
            meds = [contrast(w, k(a, c, seed=s), k(b, c, seed=s))["med"] for s in (11, 12, 13)]
            P(f"  {c:9s} {a}-{b}: " + ", ".join(f"{m:+.4f}" for m in meds))

    P("\n== Matched reductions (Top-k minus alternative), R2")
    for arm in ("global_thresh", "pca_64", "random_k", "rand_proj_topk"):
        for c in ("z", "floor0.25", "center"):
            P(f"  {arm:15s} {c:9s} " + fmt(contrast(w, k("topk", c), k(arm, c))))
    P("\n== k sweep, median R2 (z | floor0.25)")
    for kk in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]:
        rep = "topk" if kk == 64 else ("preact" if kk == 16384 else f"topk{kk}")
        P(f"  k={kk:5d} {w[k(rep, 'z')].median():+.4f} | {w[k(rep, 'floor0.25')].median():+.4f}")

    P("\n== Position-held-out folds")
    for name, ww in (("R2", wr), ("Spearman", ws)):
        for c in ("z", "floor0.25", "center", "nested"):
            meds = "  ".join(f"{r} {ww[k(r, c, 'position')].median():+.4f}" for r in
                             ("site_aa", "dense", "zscored", "rand_proj", "preact", "topk"))
            P(f"  {name} {c:9s} {meds}")
            for a, b in (("zscored", "preact"), ("preact", "topk"), ("dense", "topk"),
                         ("rand_proj", "preact")):
                P(f"     {a}-{b}: " + fmt(contrast(ww, k(a, c, 'position'), k(b, c, 'position'))))

    P("\n== Penalty at a grid edge (share of folds), random folds")
    e = d[(d.scheme == "random") & (d.fold_seed == 11)].groupby(["rep", "conv"]).edge.mean()
    P(e[e > 0].round(3).to_string() if (e > 0).any() else "  none")

    r = contrast(w, k("topk", "z"), k("global_thresh", "z"), 0.90)
    P(f"  z         topk-global_thresh: median {r['med']:+.4f} 90% [{r['lo']:+.4f}, {r['hi']:+.4f}]")
    P("\n== Equivalence (90% intervals), random folds, nested and floor")
    for c in ("nested", "floor0.25", "center"):
        for a, b in (("dense", "preact"), ("dense", "topk")):
            r = contrast(w, k(a, c), k(b, c), 0.90)
            P(f"  {c:9s} {a}-{b}: median {r['med']:+.4f} 90% [{r['lo']:+.4f}, {r['hi']:+.4f}] "
              f"smallest margin {max(abs(r['lo']), abs(r['hi'])):.4f}")

    vp = pd.read_csv(O / "variants_per_site.csv").set_index("assay")
    vps = (vp.n / vp.sites).reindex(wr.index)
    keep = vps[vps > 1.5].index
    P(f"\n== Excluding {len(wr) - len(keep)} assays with <=1.5 variants per site")
    for c in ("z", "nested"):
        P(f"  {c} dense-topk: " + fmt(contrast(w.loc[keep], k("dense", c), k("topk", c))))

    P("\n== Convention chosen on validation (share of folds), random folds, seed 11")
    nd = d[(d.conv == "nested") & (d.scheme == "random") & (d.fold_seed == 11) & d.picks.notna()]
    for rep in ("dense", "zscored", "rand_proj", "preact", "topk"):
        g = nd[nd.rep == rep]
        if len(g):
            cnt = pd.Series(";".join(g.picks.astype(str)).split(";")).value_counts(normalize=True)
            P(f"  {rep:10s} " + ", ".join(f"{c} {v:.2f}" for c, v in cnt.items()))

    P("\n== Benjamini-Hochberg over all reported contrasts (protein sign tests)")
    allp = []
    for name, ww in (("R2", wr), ("Spearman", ws)):
        for sch in ("random", "position"):
            cs = CONVS if sch == "random" else ["z", "floor0.25", "center", "nested"]
            for c in cs:
                for a, b in (("zscored", "preact"), ("preact", "topk"), ("dense", "topk"),
                             ("dense", "preact"), ("rand_proj", "preact")):
                    if k(a, c, sch) in ww and k(b, c, sch) in ww:
                        r = contrast(ww, k(a, c, sch), k(b, c, sch))
                        allp.append((f"{name}|{sch}|{c}|{a}-{b}", r["p"]))
    ps = np.array([p for _, p in allp])
    order = np.argsort(ps)
    m_ = len(ps)
    q = np.minimum.accumulate((ps[order] * m_ / np.arange(1, m_ + 1))[::-1])[::-1]
    qv = np.empty(m_)
    qv[order] = np.minimum(q, 1.0)
    P(f"  {m_} contrasts; {int((qv < 0.05).sum())} with BH q < 0.05")
    pd.DataFrame({"contrast": [c for c, _ in allp], "p": ps, "q_bh": qv}).to_csv(
        O / "study13_bh.csv", index=False)

    fam = family(wr, ws)
    fam.to_csv(O / "study13_family.csv", index=False)
    P("\n== Confirmatory family (Holm over all rows)")
    P(fam.to_string())
    text = "\n".join(out)
    (O / "study13_numbers.txt").write_text(text)
    print(text)


def torch_positions(a):
    import torch
    return torch.load(O / "scaleup_stores" / f"{a}.pt", weights_only=False)["positions"]


def family(wr, ws):
    tests = [
        ("Encoding cost is positive under z-scoring", wr, k("zscored", "z"), k("preact", "z")),
        ("Top-k cost is negative under z-scoring", wr, k("preact", "z"), k("topk", "z")),
        ("Clipping test values raises the z-scored pre-Top-k code", wr, k("preact", "zclip"), k("preact", "z")),
        ("Clipping only rare columns raises the z-scored pre-Top-k code", wr, k("preact", "zclip_rare"), k("preact", "z")),
        ("Dense leads Top-k code, z-scoring", wr, k("dense", "z"), k("topk", "z")),
        ("Dense leads Top-k code, selected on validation", wr, k("dense", "nested"), k("topk", "nested")),
        ("Dense leads Top-k code, selected on validation (Spearman)", ws, k("dense", "nested"), k("topk", "nested")),
        ("Random projection leads pre-Top-k code, selected on validation", wr, k("rand_proj", "nested"), k("preact", "nested")),
        ("Top-k differs from a global threshold, z-scoring", wr, k("topk", "z"), k("global_thresh", "z")),
        ("Top-k beats random 64 coordinates, z-scoring", wr, k("topk", "z"), k("random_k", "z")),
        ("Top-k beats rank-64 PCA, z-scoring", wr, k("topk", "z"), k("pca_64", "z")),
        ("Top-k cost is nonzero, selected on validation", wr, k("preact", "nested"), k("topk", "nested")),
        ("Encoding cost is nonzero, selected on validation", wr, k("zscored", "nested"), k("preact", "nested")),
    ]
    rows = []
    for claim, w, a, b in tests:
        r = contrast(w, a, b)
        rows.append(dict(claim=claim, median=r["med"], lo=r["lo"], hi=r["hi"],
                         assays=f"{r['ahead']}/{r['n']}", proteins=f"{r['wp']}/{r['np_']}",
                         p_protein=r["p"]))
    f = pd.DataFrame(rows)
    f["holm"] = holm(f.p_protein.values)
    f["survives"] = f.holm < 0.05
    return f


if __name__ == "__main__":
    main()
