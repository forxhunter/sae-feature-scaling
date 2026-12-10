#!/usr/bin/env python3
"""Numbers stated in the revised manuscript that no other summary file holds.

Each block recomputes its values from outputs/ or from the ProteinGym files and prints
them. verify_revision.py reads the printed file.

Output: outputs/revision_numbers.txt
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
DMS = Path("/mnt/storage/2026_Multi/data/proteingym/DMS_ProteinGym_substitutions")
MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
lines: list[str] = []


def P(s=""):
    print(s)
    lines.append(s)


def selection():
    P("== Assay selection (scaleup_select_assays.py logic, metadata only)")
    files = sorted(DMS.glob("*.csv"))
    P(f"substitution assays in ProteinGym: {len(files)}")
    rows = []
    for f in files:
        d = pd.read_csv(f, usecols=["mutant", "mutated_sequence"])
        ok = d["mutant"].str.match(MUT)
        if ok.sum() < 300:
            continue
        pos = d.loc[ok, "mutant"].str.extract(MUT)[1].astype(int)
        L = len(d["mutated_sequence"].iloc[0])
        rows.append(dict(assay=f.stem, coverage=pos.nunique() / L, length=L))
    m = pd.DataFrame(rows)
    lo, hi = m[m.coverage < 0.75], m[m.coverage >= 0.75]
    P(f"with at least 300 single-substitution variants: {len(m)}")
    P(f"coverage below 0.75: {len(lo)}; at or above 0.75: {len(hi)}")
    sel = pd.read_csv(O / "scaleup_assays.csv")
    used = pd.read_csv(O / "study7_stages_fair.csv").assay
    P(f"selected: {len(sel)} (low {int((sel.coverage < 0.75).sum())}, "
      f"high {int((sel.coverage >= 0.75).sum())}); analysed: {len(used)}; "
      f"excluded: {sorted(set(sel.assay) - set(used))}")
    P(f"analysed assays below 0.75: {int((sel[sel.assay.isin(used)].coverage < 0.75).sum())}; "
      f"pool after the same exclusions: {len(m) - (len(sel) - len(used))}")
    for a in sorted(set(sel.assay) - set(used)):
        d = pd.read_csv(DMS / f"{a}.csv", usecols=["mutant"])
        pos = d["mutant"].str.extract(MUT)[1].dropna().astype(int)
        P(f"{a}: single substitutions within the first 1024 residues: {int((pos <= 1024).sum())} "
          f"(extraction threshold 200)")
    return used


def sizes(used):
    P("\n== Library and fitting sizes")
    n = np.array([len(torch.load(O / "scaleup_stores" / f"{a}.pt", weights_only=False)["y"])
                  for a in used])
    P(f"variants per assay: min {n.min()}, median {np.median(n):.1f}, max {n.max()}")
    nf = 0.8 * 0.85 * np.median(n)
    P(f"median fitting size (0.8 x 0.85 x median n): {nf:.0f}; sqrt(n_f - 1) = "
      f"{np.sqrt(round(nf) - 1):.1f}; 7 sqrt(n_f) = {7 * np.sqrt(round(nf)):.0f}")
    over = []
    for a in used:
        d = torch.load(O / "scaleup_stores" / f"{a}.pt", weights_only=False)
        pos = np.asarray(d["positions"] if "positions" in d else d["pos"])
        over.append(int(((pos + 1) >= 1022).sum()))
    P(f"variants at 1-based sites 1022 or above, over the analysed assays: {sum(over)}")


def latents():
    P("\n== Live and rare latents (study6_conditioning_full.csv, all variants of each assay)")
    d = pd.read_csv(O / "study6_conditioning_full.csv")
    for pre, name in (("P", "pre-Top-k"), ("T", "Top-k")):
        P(f"{name}: live median {np.floor(d[pre + '_live'].median()):.0f}, rare median "
          f"{np.floor(d[pre + '_rare'].median()):.0f}, smallest live SD median "
          f"{d[pre + '_min_sd'].median():.2e}")


def edges():
    P("\n== Share of folds with the selected penalty at a grid edge (random folds, seed 11)")
    d = pd.concat([pd.read_csv(p) for p in sorted((O / "study13").glob("*.csv"))])
    d = d[(d.scheme == "random") & (d.fold_seed == 11)]
    worst = 0.0
    for rep in ("dense", "zscored", "preact", "topk"):
        s = d[d.rep == rep].groupby("conv").edge.mean()   # edge is a per-assay share of folds
        P(f"{rep}: max over conventions {100 * s.max():.1f}% ({s.idxmax()})")
        worst = max(worst, s.max())
    P(f"largest of the four: {100 * worst:.1f}%")


def subset():
    P("\n== 20-assay subset of the original submission (soundness_checks.csv)")
    d = pd.read_csv(O / "soundness_checks.csv")
    P(f"assays {len(d)}; dense median under z {d.dense_z.median():.3f}; under floor "
      f"{d.dense_floor.median():.3f}; median paired change {(d.dense_floor - d.dense_z).median():+.4f}")


def subset_paired():
    """Paired comparison on the 20-assay subset of the original floor sweep, and the
    source of the random-projection values printed in the original Results."""
    P("\n== 20-assay subset of the original floor sweep: paired comparison with the dense input")
    sub = list(pd.read_csv(O / "soundness_checks.csv").assay)
    b = pd.read_csv(O / "study10_wide.csv", index_col=0)
    w = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    for name, t, key in (("original protocol", b.loc[sub], lambda r, c: f"{r}|{c}|random"),
                         ("main protocol", w.loc[sub], lambda r, c: f"{r}|{c}|random|11")):
        dz = t[key("dense", "z")]
        P(f"{name}: dense median under z {dz.median():.3f}; under centring "
          f"{t[key('dense', 'center')].median():.3f}")
        for q in ("0.10", "0.25", "0.50", "0.75"):
            x = t[key("preact", f"floor{q}")]
            P(f"  floor q={q}: pre-Top-k median {x.median():.3f}; dense (z) minus pre-Top-k, "
              f"paired median {(dz - x).median():+.3f}; pre-Top-k ahead on "
              f"{int((x > dz).sum())} of {len(x)} assays")
    P("\n== Random projection minus pre-Top-k code, original protocol")
    o = pd.read_csv(O / "study7_stages_fair.csv")
    P(f"original run (study7_stages_fair.csv): z-scored projection minus z-scored code "
      f"{(o.rand_proj - o.preact_z).median():.3f}; z-scored projection minus floored code "
      f"{(o.rand_proj - o.preact_floor).median():.3f}")
    P(f"re-run (study10): z on both {(b['rand_proj|z|random'] - b['preact|z|random']).median():.3f}; "
      f"floor q=0.25 on both {(b['rand_proj|floor0.25|random'] - b['preact|floor0.25|random']).median():.3f}")


def stored_codes():
    P("\n== Stored Top-k codes (released module, float16) against recomputed codes "
      "(check_stored_codes.py), median across assays [min, max]")
    d = pd.read_csv(O / "stored_code_agreement.csv")
    P(f"assays {len(d)}")
    for col, name, fmt in (
            ("entry_overlap", "nonzero entries of the recomputed code also nonzero in the stored code", "{:.4f}"),
            ("rows_identical_support", "variants with identical support", "{:.3f}"),
            ("rare_latents", "rare latents of the Top-k code", "{:.0f}"),
            ("rare_latents_identical_support", "rare latents with identical support", "{:.3f}"),
            ("rare_entry_overlap", "nonzero entries of rare latents also nonzero in the stored code", "{:.4f}"),
            ("relerr_median", "median relative difference of shared values", "{:.1e}"),
            ("rare_relerr_median", "median relative difference of shared values, rare latents", "{:.1e}"),
            ("relerr_p99", "99th percentile of the relative difference", "{:.4f}"),
            ("rare_relerr_p99", "99th percentile of the relative difference, rare latents", "{:.4f}")):
        v = d[col]
        P(f"{name}: {fmt.format(v.median())} [{fmt.format(v.min())}, {fmt.format(v.max())}]")


def second_round():
    """Numbers added after an internal re-review of the revised text."""
    from summarize_study13 import contrast, k
    d = pd.concat([pd.read_csv(f) for f in sorted((O / "study13").glob("*.csv"))])
    x = d[(d.scheme == "random") & (d.fold_seed == 11) & (d.conv == "z")]
    P("\n== Largest standardized test value under z-scoring (maximum over folds, per assay)")
    for rep, name in (("dense", "dense input"), ("preact", "pre-Top-k code"), ("topk", "Top-k code")):
        g = x[x.rep == rep]
        P(f"{name}: median over assays {g.max_test_z.median():.0f}; assays with a value above 100: "
          f"{int((g.frac_test_over100 > 0).sum())} of {len(g)}; share of test variants with a value "
          f"above 100: median {g.frac_test_over100.median():.3f}")
    w = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    P("\n== Block 60, paired changes for the Top-k code (protein bootstrap, 95%)")
    w = w.copy()
    w["gap_z"] = w[k("dense", "z")] - w[k("topk", "z")]
    w["gap_sel"] = w[k("dense", "nested")] - w[k("topk", "nested")]
    for name, a, b in (("gap dense - Top-k: z minus selected", "gap_z", "gap_sel"),
                       ("Top-k code: selected minus z", k("topk", "nested"), k("topk", "z")),
                       ("Top-k code: validation and test values clipped minus z", k("topk", "zclip"), k("topk", "z")),
                       ("Top-k code: max-abs minus z", k("topk", "maxabs"), k("topk", "z")),
                       ("Top-k code: centring minus z", k("topk", "center"), k("topk", "z")),
                       ("pre-Top-k code: selected minus z", k("preact", "nested"), k("preact", "z"))):
        r = contrast(w, a, b)
        P(f"{name}: {r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] proteins {r['wp']}/{r['np_']} "
          f"p={r['p']:.1e}")
    r = contrast(w, "gap_z", "gap_sel")
    P(f"share of the z-scored gap removed (ratio of medians): "
      f"{1 - w.gap_sel.median() / w.gap_z.median():.2f}")
    P("\n== Equivalence margin: |block 60 - final block| in R2, eight library-property pairs")
    # Mean held-out R2 over 20 splits, as printed in the prediction table of the ESI (layer 60, final).
    pairs = {"OXDA activity": (0.274, 0.281), "OXDA expression": (0.383, 0.389),
             "KRAS abundance": (0.598, 0.577), "KRAS binding": (0.774, 0.761),
             "PTEN abundance": (0.468, 0.487), "PTEN activity": (0.524, 0.548),
             "RBD expression": (0.741, 0.649), "RBD binding": (0.700, 0.624)}
    diffs = {n: abs(a - b) for n, (a, b) in pairs.items()}
    P("; ".join(f"{n} {v:.3f}" for n, v in diffs.items()))
    P(f"range {min(diffs.values()):.3f} to {max(diffs.values()):.3f}; median from the rounded table "
      f"values {np.median(list(diffs.values())):.3f}")
    P("\n== Random folds, site + amino-acid baseline")
    r = contrast(w, k("dense", "z"), k("site_aa", "z"))
    P(f"site_aa median R2 {w[k('site_aa', 'z')].median():.3f}; dense - site_aa {r['med']:+.3f} "
      f"[{r['lo']:+.3f}, {r['hi']:+.3f}]")
    P("\n== Position-held-out folds: does the validation block share a site with the fitting set?")
    from study13_main import inner_split, position_folds
    shared, frac = 0, []
    names = sorted(pd.read_csv(O / "study7_stages_fair.csv").assay)
    for a in names:
        st = torch.load(O / "scaleup_stores" / f"{a}.pt", weights_only=False)
        pos = np.asarray(st["positions"])
        assign = position_folds(pos, 5)
        hit = 0
        for f in range(5):
            tr, va = inner_split(np.flatnonzero(assign != f), f, "position")
            common = np.intersect1d(pos[tr], pos[va])
            hit = max(hit, len(common))
            frac.append(np.isin(pos[va], common).mean())
            assert len(np.intersect1d(pos[np.flatnonzero(assign == f)], pos[tr])) == 0
            assert len(np.intersect1d(pos[np.flatnonzero(assign == f)], pos[va])) == 0
        shared += hit > 0
    P(f"assays in which some fold has a site in both fitting and validation sets: {shared} of "
      f"{len(names)}; share of validation variants at a shared site, per fold: median "
      f"{np.median(frac):.3f}, max {np.max(frac):.3f}")
    P("test variants never share a site with fitting or validation variants (asserted)")


def gap_shares():
    """Share of the z-scored dense-minus-code gap that the selected scaling removes."""
    from summarize_study13 import k
    P("\n== Released codes: median gap to the dense input (z, selected) and share removed "
      "(1 - ratio of medians)")
    rows = []
    w = pd.read_csv(O / "study15_wide_r2.csv", index_col=0)
    for L in (18, 24, 30):
        rows.append((f"InterPLM L1 code, ESM-2 layer {L}",
                     w[f"{L}|dense|z"] - w[f"{L}|sae|z"],
                     w[f"{L}|dense|nested"] - w[f"{L}|sae|nested"]))
    d = d14 = (pd.read_csv(O / "study14_layers.csv") if (O / "study14_layers.csv").exists() else
         pd.concat([pd.read_csv(f) for f in sorted((O / "study14").glob("*.csv"))], ignore_index=True))
    w60 = pd.read_csv(O / "study13_wide_r2.csv", index_col=0)
    for L in (20, 40, 60, 70):
        if L == 60:
            gz = w60[k("dense", "z")] - w60[k("topk", "z")]
            gs = w60[k("dense", "nested")] - w60[k("topk", "nested")]
        else:
            g = d[d.layer == L]
            b = g.assign(key=g.rep + "|" + g.conv).pivot_table(index="assay", columns="key", values="r2")
            gz, gs = b["dense|z"] - b["topk|z"], b["dense|nested"] - b["topk|nested"]
        rows.append((f"Top-k code, ESMC-6B block {L}", gz, gs))
    gz = w60[k("dense", "z")] - w60[k("preact", "z")]
    gs = w60[k("dense", "nested")] - w60[k("preact", "nested")]
    rows.append(("pre-Top-k code, ESMC-6B block 60 (intermediate)", gz, gs))
    w24 = pd.read_csv(O / "round3_study24_wide_r2.csv", index_col=0)
    for L in (16, 24, 32):
        rows.append((f"InterProt Top-k code, ESM-2 layer {L}",
                     w24[f"{L}|dense|z|random"] - w24[f"{L}|topk|z|random"],
                     w24[f"{L}|dense|nested|random"] - w24[f"{L}|topk|nested|random"]))
    for name, gz, gs in rows:
        share = 1 - gs.median() / gz.median()
        P(f"{name}: {gz.median():+.3f} -> {gs.median():+.3f}, share removed {share:.2f} "
          f"({100 * share:.0f}%), assays {len(gz)}")
    # Added after the second independent read: the share is a ratio of two medians and was
    # printed without an interval. Whole proteins are resampled, as for every other interval.
    from summarize_study13 import contrast, protein_of
    P("\n== Share removed with a 95% protein-bootstrap interval, and the paired reduction of "
      "the gap (z minus selected)")
    for name, gz, gs in rows:
        d = pd.DataFrame({"gz": gz, "gs": gs}).dropna()
        prot = np.array([protein_of(a) for a in d.index])
        uniq = np.unique(prot)
        by = {u: np.where(prot == u)[0] for u in uniq}
        rng = np.random.default_rng(0)
        zv, sv = d.gz.values, d.gs.values
        boot = []
        for _ in range(10000):
            idx = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq), replace=True)])
            mz = np.median(zv[idx])
            boot.append(1 - np.median(sv[idx]) / mz if mz > 0 else np.nan)
        boot = np.array(boot)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        r = contrast(d, "gz", "gs")
        P(f"{name}: share removed {100 * (1 - d.gs.median() / d.gz.median()):.0f}% "
          f"[{100 * lo:.0f}%, {100 * hi:.0f}%]; paired reduction of the gap {r['med']:+.3f} "
          f"[{r['lo']:+.3f}, {r['hi']:+.3f}] proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
    # The one-hot site plus amino-acid baseline of study13 uses the same variants and folds
    # as the ESMC-6B stores, so the lead of each representation over it is a paired difference.
    P("\n== Lead over the site plus amino-acid baseline, random folds, selected convention "
      "(ESMC-6B; baseline from study13)")
    base = w60[k("site_aa", "nested")]
    r = contrast(pd.DataFrame({"a": w60[k("dense", "nested")], "b": base}), "a", "b")
    P(f"baseline median R2 {base.median():.3f}; dense input (block 60) minus baseline "
      f"{r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] proteins {r['wp']}/{r['np_']}")
    for L in (20, 40, 60, 70):
        if L == 60:
            cols = {rep: w60[k(rep, "nested")] for rep in ("dense", "preact", "topk")}
            colz = w60[k("topk", "z")]
        else:
            g = d14[d14.layer == L]
            b = g.assign(key=g.rep + "|" + g.conv).pivot_table(index="assay", columns="key", values="r2")
            cols = {rep: b[f"{rep}|nested"] for rep in ("dense", "preact", "topk")}
            colz = b["topk|z"]
        for rep in ("dense", "preact", "topk"):
            r = contrast(pd.DataFrame({"a": cols[rep], "b": base}), "a", "b")
            P(f"block {L} {rep} minus baseline: {r['med']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
              f"proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")
        r = contrast(pd.DataFrame({"a": colz, "b": w60[k("site_aa", "z")]}), "a", "b")
        P(f"block {L} topk minus baseline, both z-scored: {r['med']:+.3f} [{r['lo']:+.3f}, "
          f"{r['hi']:+.3f}] proteins {r['wp']}/{r['np_']} p={r['p']:.1e}")


def main():
    used = selection()
    sizes(list(used))
    latents()
    edges()
    subset()
    stored_codes()
    subset_paired()
    second_round()
    gap_shares()
    (O / "revision_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
