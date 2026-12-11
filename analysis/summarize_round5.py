#!/usr/bin/env python3
"""Numbers of the round-5 analyses B1 and B3 (outputs/prereg_round5.md).

B1: magnitude cells of the released InterPLM L1 codes (study27).
B3: fitting-size curve of the regression probes (study28).

Statistics as in summarize_study13.py: median paired difference over assays, 95%
protein-bootstrap interval, numbers of assays and proteins in which the difference is
positive. Round 5 adds no hypothesis test, so no p value is printed. A share is a ratio of
two medians; its interval resamples whole proteins (10,000 resamples, seed 0).

Output: outputs/round5_numbers.txt, outputs/round5_study27_wide_r2.csv,
        outputs/round5_study28_wide_r2.csv, outputs/round5_cells.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inference_revision import protein_of
from summarize_round3 import load, wide
from summarize_study13 import contrast as _contrast

O = Path(__file__).resolve().parent / "outputs"
MARGIN = 0.0198
BINS = ("below 0.01", "0.01 to 0.1", "0.1 to 1", "1 or more")
SIZES = (48, 96, 192, 384, 0)
lines = []


def P(s=""):
    print(s)
    lines.append(s)


def contrast(w, a, b):
    """summarize_study13.contrast; a cell that holds no latent in any assay gives differences
    that are all exactly zero, for which the sign count is undefined and reported as 0/0."""
    x = (w[a] - w[b]).dropna()
    if len(x) and (x == 0).all():
        return dict(med=0.0, lo=0.0, hi=0.0, ahead=0, n=len(x), wp=0, np_=0)
    return _contrast(w, a, b)


def fmt(r):
    return (f"{r['med']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] assays {r['ahead']}/{r['n']} "
            f"proteins {r['wp']}/{r['np_']}")


def share(num, den, reps=10000, seed=0):
    """Ratio of the medians of two per-assay series, with a protein-bootstrap interval."""
    x = pd.concat([num, den], axis=1).dropna()
    g = np.array([protein_of(a) for a in x.index])
    uniq = np.unique(g)
    rows = {u: np.flatnonzero(g == u) for u in uniq}
    v = x.values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        i = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq), True)])
        m = np.median(v[i], axis=0)
        out.append(m[0] / m[1] if m[1] != 0 else np.nan)
    m = np.median(v, axis=0)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return m[0] / m[1], lo, hi


def b1():
    d = load_main("study27")
    if d is None:
        P("== B1: no output yet")
        return
    w = wide(d, ["layer", "rep", "conv"])
    w.to_csv(O / "round5_study27_wide_r2.csv")
    c = pd.concat([pd.read_csv(f) for f in sorted((O / "study27").glob("*__cells.csv"))], ignore_index=True)
    P(f"== B1: magnitude of the rare latents of the released L1 codes, random folds, assays {len(w)} "
      f"(complete rows {int(w.notna().all(axis=1).sum())})")
    w15 = pd.read_csv(O / "study15_wide_r2.csv", index_col=0).reindex(w.index)
    cells_out = []
    verdict = []
    for L in (18, 24, 30):
        k = lambda conv, rep="sae": f"{L}|{rep}|{conv}"
        P(f"-- layer {L}")
        P("  median R2: " + "  ".join(f"{cv} {w[k(cv)].median():+.4f}" for cv in
                                      ("z", "center", "zclip", "zclip_rare", "zclip_common")))
        for cv in ("z", "center", "zclip", "zclip_rare"):
            P(f"  {cv} arm against study15: largest |difference| {(w[k(cv)] - w15[k(cv)]).abs().max():.2e}, "
              f"difference of medians {w[k(cv)].median() - w15[k(cv)].median():+.1e}")
        dz = (w[k("z")] - w15[k("z")]).abs()
        for a_ in dz[dz > 0.01].index:
            P(f"  z arm differs from study15 by more than 0.01 on {a_}: {w.loc[a_, k('z')]:+.3f} "
              f"against {w15.loc[a_, k('z')]:+.3f}")
        rec = lambda cv: w[k(cv)] - w[k("z")]
        P("  recovery (arm - z):")
        P("    centring:                      " + fmt(contrast(w, k("center"), k("z"))))
        P("    all latents clipped:           " + fmt(contrast(w, k("zclip"), k("z"))))
        allr = contrast(w, k("zclip_rare"), k("z"))
        P("    all rare latents clipped:      " + fmt(allr))
        P("    all common latents clipped:    " + fmt(contrast(w, k("zclip_common"), k("z"))))
        for i, b in enumerate(BINS):
            P(f"    rare, ratio {b:12s}:      " + fmt(contrast(w, k(f"zclip_rare_m{i}"), k("z"))))
        for i, b in enumerate(BINS):
            P(f"    common, ratio {b:12s}:    " + fmt(contrast(w, k(f"zclip_common_m{i}"), k("z"))))
        P("    rare, ratio below 0.1:         " + fmt(contrast(w, k("zclip_rare_lt0.1"), k("z"))))
        P("    rare, ratio below 1:           " + fmt(contrast(w, k("zclip_rare_lt1"), k("z"))))
        sh = {}
        for name, cv in (("below 0.1", "zclip_rare_lt0.1"), ("below 1", "zclip_rare_lt1"),
                         ("1 or more", "zclip_rare_m3")):
            s, lo, hi = share(rec(cv), rec("zclip_rare"))
            sh[name] = s
            P(f"    share of the rare-latent recovery, rare latents with ratio {name}: "
              f"{s:.3f} [{lo:.3f}, {hi:.3f}]")
        for i, b_ in enumerate(BINS[:3]):
            s_, lo, hi = share(rec(f"zclip_rare_m{i}"), rec("zclip_rare"))
            P(f"    share of the rare-latent recovery, single cell, rare latents with ratio {b_}: "
              f"{s_:.3f} [{lo:.3f}, {hi:.3f}]")
        for name, cv in (("centring", "center"), ("clipping all latents", "zclip")):
            s_, lo, hi = share(rec("zclip_rare_lt0.1"), rec(cv))
            P(f"    rare latents with ratio below 0.1, share of the recovery from {name}: "
              f"{s_:.3f} [{lo:.3f}, {hi:.3f}]")
        x = pd.DataFrame({"lt1": w[k("zclip_rare_lt1")], "all": w[k("zclip_rare")],
                          "ge1": w[k("zclip_rare_m3")], "lt01": w[k("zclip_rare_lt0.1")]})
        P("    all rare clipped - rare below 1 clipped:  " + fmt(contrast(x, "all", "lt1")))
        P("    rare below 1 clipped - rare 1 or more clipped: " + fmt(contrast(x, "lt1", "ge1")))
        common_max = max(abs(contrast(w, k(f"zclip_common_m{i}"), k("z"))["med"]) for i in range(4))
        P(f"    largest |median change| from clipping one common cell: {common_max:.4f}")
        P("  threshold arms (activations below tau x median nonzero activation set to zero):")
        thr_ok = True
        for tau in ("0.001", "0.01", "0.1"):
            r = f"sae_thr{tau}"
            P(f"    tau {tau}: median R2 under z {w[k('z', r)].median():+.4f}, under centring "
              f"{w[k('center', r)].median():+.4f}")
            a = pd.DataFrame({"t": w[k("z", r)], "z": w[k("z")], "tc": w[k("center", r)],
                              "c": w[k("center")], "rare": w[k("zclip_rare")]})
            rz = contrast(a, "t", "z")
            P("      thresholded - full code, z:        " + fmt(rz))
            P("      thresholded - full code, centring: " + fmt(contrast(a, "tc", "c")))
            P("      rare clipped - thresholded, z:     " + fmt(contrast(a, "rare", "t")))
            thr_ok &= rz["med"] < allr["med"]
        g = c[c.layer == L]
        per = g.groupby(["assay", "cell"]).agg(latents=("latents", "mean"), exceed=("exceed", "mean"),
                                               exceed_latents=("exceed_latents", "mean"),
                                               factor=("factor_median", "median"),
                                               factor_p90=("factor_p90", "median"),
                                               med=("median_nonzero", "mean")).reset_index()
        P(f"  median nonzero activation of the code in the fitting rows, median over assays: "
          f"{per.groupby('assay').med.first().median():.4f}")
        tot = per[per.cell.str.startswith("rare")].groupby("assay").latents.sum()
        weak = (per[per.cell.isin(["rare_m0", "rare_m1"])].groupby("assay").latents.sum() / tot)
        P(f"  rare latents with ratio below 0.1: {per[per.cell.isin(['rare_m0', 'rare_m1'])].groupby('assay').latents.sum().median():.0f} "
          f"per assay (median), {100 * weak.median():.1f}% of the rare latents (median over assays; "
          f"range {100 * weak.min():.1f}% to {100 * weak.max():.1f}%)")
        P("  cells (median over assays of the per-fold mean):")
        for kind in ("rare", "common"):
            for i, b in enumerate(BINS):
                q = per[per.cell == f"{kind}_m{i}"].set_index("assay")
                frac = (q.latents / tot).median() if kind == "rare" else np.nan
                P(f"    {kind:6s} ratio {b:12s}: latents {q.latents.median():8.1f}"
                  + (f" ({100 * frac:.1f}% of rare)" if kind == "rare" else "")
                  + f", with a held-out value above the fitting maximum {q.exceed_latents.median():7.1f}"
                  f" ({100 * (q.exceed_latents / q.latents.clip(lower=1e-9)).median():.1f}%)"
                  f", factor above the maximum: median {q.factor.median():.2f}, 90th percentile "
                  f"{q.factor_p90.median():.2f}")
                cells_out.append(dict(layer=L, kind=kind, bin=b, latents=q.latents.median(),
                                      share_of_rare=frac, exceed_latents=q.exceed_latents.median(),
                                      exceed_share=(q.exceed_latents / q.latents.clip(lower=1e-9)).median(),
                                      factor=q.factor.median(), factor_p90=q.factor_p90.median(),
                                      recovery=contrast(w, k(f"zclip_{kind}_m{i}"), k("z"))["med"]))
        verdict.append((L, sh["below 0.1"], sh["below 1"], sh["1 or more"], common_max, thr_ok))
    pd.DataFrame(cells_out).to_csv(O / "round5_cells.csv", index=False)
    P("\n-- Predictions and decision rule of the plan")
    P("   P1 (rare latents with ratio below 0.1 give at least half of the rare-latent recovery): "
      + "; ".join(f"layer {L} {a:.3f} {'holds' if a >= 0.5 else 'fails'}" for L, a, *_ in verdict))
    P("   P2 (rare latents with ratio of 1 or more give less than a quarter): "
      + "; ".join(f"layer {L} {c_:.3f} {'holds' if c_ < 0.25 else 'fails'}" for L, _, _, c_, *_ in verdict))
    P("   P3 (clipping the common latents of any bin changes R2 by less than 0.01): "
      + "; ".join(f"layer {L} {m:.4f} {'holds' if m < 0.01 else 'fails'}" for L, *_, m, _ in verdict))
    P("   P4 (thresholding recovers less than clipping all rare latents at every tau): "
      + "; ".join(f"layer {L} {'holds' if t else 'fails'}" for L, *_, t in verdict))
    if all(a >= 0.5 for _, a, *_ in verdict):
        rule = "first branch: weakly active = largest fitting activation below 0.1 x median nonzero activation"
    elif all(b >= 0.5 for _, _, b, *_ in verdict) and all(c_ < 0.5 for _, _, _, c_, *_ in verdict):
        rule = "second branch: weakly active = largest fitting activation below the median nonzero activation"
    else:
        rule = "third branch: 'weakly active' is removed from the title"
    P("   decision rule: " + rule)


def load_main(name):
    files = [f for f in sorted((O / name).glob("*.csv")) if not f.name.endswith("__cells.csv")]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def b3():
    d = load_main("study28")
    if d is None:
        P("\n== B3: no output yet")
        return
    m = d.groupby(["assay", "family", "rep", "size", "conv"], as_index=False).agg(
        r2=("r2", "mean"), draws=("draw", "nunique"))
    w = wide(m, ["family", "rep", "size", "conv"])
    w.to_csv(O / "round5_study28_wide_r2.csv")
    diag = d[d.conv == "z"].groupby(["assay", "family", "rep", "size"], as_index=False).agg(
        live=("live", "mean"), single=("single", "mean"), unseen=("unseen", "mean"),
        max_z=("max_test_z", "mean"))
    P(f"\n== B3: fitting-size curve, random folds, assays {len(w)}")
    P("   size is the number of rows outside the test fold that are used; 85% of them are "
      "fitting rows, 15% validation rows; 'full' is the stored design")
    n_full = d[d["size"] == 0].groupby("assay").n.first()
    P(f"   full size: rows outside a test fold, median over assays {0.8 * n_full.median():.0f} "
      f"(ESM-2 and ESMC families pooled; range {0.8 * n_full.min():.0f} to {0.8 * n_full.max():.0f})")
    fams = (("esm2_l24", "sae", "L1 code, ESM-2 layer 24"), ("esmc_b60", "preact", "pre-Top-k code, block 60"),
            ("esmc_b60", "topk", "Top-k code, block 60"))
    summary = {}
    for fam, rep, label in fams:
        P(f"-- {label}")
        for s in SIZES:
            k = lambda r_, cv, s_=s: f"{fam}|{r_}|{s_}|{cv}"
            name = "full" if s == 0 else f"{s:4d}"
            n = int(w[k(rep, "z")].notna().sum())
            P(f"  size {name} (assays {n}): median R2  dense z {w[k('dense', 'z')].median():+.4f} "
              f"selected {w[k('dense', 'nested')].median():+.4f} | code z {w[k(rep, 'z')].median():+.4f} "
              f"clipped {w[k(rep, 'zclip')].median():+.4f} centring {w[k(rep, 'center')].median():+.4f} "
              f"selected {w[k(rep, 'nested')].median():+.4f}")
            g = pd.DataFrame({cv: w[k("dense", cv)] - w[k(rep, cv)] for cv in ("z", "nested", "center", "zclip")})
            gz = contrast(w, k("dense", "z"), k(rep, "z"))
            gn = contrast(w, k("dense", "nested"), k(rep, "nested"))
            P("     dense - code, z:         " + fmt(gz))
            P("     dense - code, selected:  " + fmt(gn))
            P("     dense - code, centring:  " + fmt(contrast(w, k("dense", "center"), k(rep, "center"))))
            cl = contrast(w, k(rep, "zclip"), k(rep, "z"))
            P("     code, clipped - z:       " + fmt(cl))
            P("     reduction of the gap from z to selected: " + fmt(contrast(g, "z", "nested")))
            P("     dense - code, clipped:   " + fmt(contrast(w, k("dense", "zclip"), k(rep, "zclip"))))
            P("     code, selected - centring: " + fmt(contrast(w, k(rep, "nested"), k(rep, "center"))))
            pk = d[(d.family == fam) & (d.rep == rep) & (d["size"] == s) & (d.conv == "nested")].picks.dropna()
            folds = [x for v in pk for x in str(v).split(";")]
            P(f"     convention selected, share of {len(folds)} folds: "
              + ", ".join(f"{cv} {100 * folds.count(cv) / len(folds):.1f}%" for cv in
                          ("z", "floor0.10", "floor0.25", "floor0.50", "floor0.75", "center")))
            q = diag[(diag.family == fam) & (diag.rep == rep) & (diag["size"] == s)]
            P(f"     latents, median over assays: live {q.live.median():.0f}, nonzero on one fitting row "
              f"{q.single.median():.0f} ({100 * (q.single / q.live).median():.1f}% of live), nonzero in test "
              f"rows only {q.unseen.median():.0f}; largest |z| in test {q.max_z.median():,.0f}")
            summary[(rep, s)] = (gz, gn, cl, g)
        P("  against the full size, same assays:")
        for s in SIZES[:-1]:
            g, gf = summary[(rep, s)][3], summary[(rep, 0)][3]
            x = pd.DataFrame({"z": g.z, "zf": gf.z, "n": g.nested, "nf": gf.nested}).dropna()
            P(f"     size {s:4d}: gap under z minus full-size gap        " + fmt(contrast(x, "z", "zf")))
            P(f"     size {s:4d}: gap under selected minus full-size gap " + fmt(contrast(x, "n", "nf")))
    P("\n-- Predictions and decision rule of the plan")
    z96, zf = summary[("sae", 96)][0]["med"], summary[("sae", 0)][0]["med"]
    P(f"   P5 (L1 code: gap under z at 96 rows larger than at full size): {z96:+.4f} against {zf:+.4f}: "
      f"{'holds' if z96 > zf else 'fails'}")
    nf = summary[("sae", 0)][1]["med"]
    dev = {s: summary[("sae", s)][1]["med"] - nf for s in SIZES[:-1]}
    P("   P6 (L1 code: gap under the selected convention within 0.02 of full size at every size), "
      "difference of the median gaps (the wording of the plan): "
      + "; ".join(f"{s} {v:+.4f}" for s, v in dev.items())
      + f": {'holds' if all(abs(v) <= 0.02 for v in dev.values()) else 'fails'}"
      + "; the paired differences are listed above under 'against the full size'")
    cl = {s: summary[("topk", s)][2]["med"] for s in SIZES}
    P("   P7 (Top-k code: clipping changes R2 by less than 0.005 at every size), median of the "
      "paired change: "
      + "; ".join(f"{s or 'full'} {v:+.4f}" for s, v in cl.items())
      + f": {'holds' if all(abs(v) < 0.005 for v in cl.values()) else 'fails'}")
    wk = lambda s_, cv: w[f"esmc_b60|topk|{s_}|{cv}"].median()
    cm = {s: wk(s, "zclip") - wk(s, "z") for s in SIZES}
    P("   P7, change of the median R2 (the wording of the plan): "
      + "; ".join(f"{s or 'full'} {v:+.4f}" for s, v in cm.items())
      + f": {'holds' if all(abs(v) < 0.005 for v in cm.values()) else 'fails'}")
    gz = {s: summary[("sae", s)][0] for s in SIZES}
    P("   decision rule (L1 code, gap under z against the margin of 0.0198): "
      + "; ".join(f"{s or 'full'} {r['med']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" for s, r in gz.items())
      + "; sizes below the margin: "
      + (", ".join(str(s or "full") for s, r in gz.items() if r["med"] < MARGIN) or "none"))


def main():
    b1()
    b3()
    (O / "round5_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
