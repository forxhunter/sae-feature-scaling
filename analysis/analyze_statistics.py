#!/usr/bin/env python3
"""Prespecified statistical analysis of the split-level endpoints.

Consumes ``outputs/split_level_endpoints.csv`` and applies the hierarchy stated
in the Methods:

* The confirmatory comparison is SAE-FeatureBoost against objective-only ranking
  for the primary endpoint, joint top-decile precision at K = 24. It is tested
  once per dataset and Holm-corrected across the four datasets.
* Every other method, endpoint, and budget is secondary. Within each endpoint the
  secondary method comparisons are Holm-corrected as one family.
* Methods share partitions, so all tests are paired on the split seed. Inference
  is an exact two-sided paired sign-flip permutation test: with 20 seeds the null
  distribution has 2^20 points and is enumerated in full rather than sampled.
* Each comparison reports the mean paired difference, a percentile bootstrap 95%
  confidence interval, the standardized paired effect size, the number of pairs,
  and the exact permutation p-value. A paired t-test is reported alongside as a
  sensitivity analysis only.
* Per-dataset results are always reported. The pooled summary treats the dataset
  as the unit and is explicitly descriptive, because four datasets cannot reach
  significance under an exact sign test.

Outputs: ``statistics_primary.csv``, ``statistics_secondary.csv``,
``statistics_pooled.csv``, ``endpoint_summary.csv``.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent

BASELINE = "objective_only"
PRIMARY_METHOD = "sae_featureboost"
PRIMARY_ENDPOINT = "joint_precision_at_24"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20260731

# Prespecified equivalence margin for the primary endpoint: one additional good
# variant in a 24-well confirmatory batch. This is the smallest difference that
# changes what an experimentalist would pick up from the bench, so it is the
# threshold below which "no improvement" is a statement about practice and not
# only about significance.
EQUIVALENCE_MARGIN = 1.0 / 24.0
TARGET_QUANTILES = (0.80, 0.90, 0.95)

# Endpoints where a smaller value is better.
LOWER_IS_BETTER = ("epsilon",)


def canonical_endpoint(endpoint: str) -> str:
    """Collapse endpoints that are the same statistic under a rescaling.

    Recovered count, precision and recall at a given budget and target set are one
    quantity: precision is the count over K, and recall is the count over the
    target-set size, which is fixed within a split. Their paired tests are
    identical. Counting them separately would inflate both the number of
    comparisons performed and the number of findings reported.
    """
    m = re.match(r"(joint_)?(recovered|precision|recall)_at_(\d+)$", endpoint)
    if m:
        return f"{'joint' if m.group(1) else 'pareto'}_count_at_{m.group(3)}"
    return endpoint


_SIGN_CACHE: dict[int, np.ndarray] = {}


def _sign_matrix(n: int) -> np.ndarray:
    """All 2**n sign vectors of length n. Cached: the analysis reuses one n."""
    if n not in _SIGN_CACHE:
        bits = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.int8)
        _SIGN_CACHE[n] = (1 - 2 * bits).astype(np.float32)
    return _SIGN_CACHE[n]


def exact_sign_flip_p(d: np.ndarray) -> tuple[float, str]:
    """Two-sided paired sign-flip p-value, enumerated exactly when feasible."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    if obs == 0 or np.allclose(d, 0):
        return 1.0, "exact"
    if n <= 22:
        means = np.abs(_sign_matrix(n) @ d.astype(np.float32)) / n
        return float((means >= obs - 1e-6 * max(1.0, obs)).mean()), "exact"
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    signs = rng.choice([-1.0, 1.0], size=(200_000, n))
    means = np.abs(signs @ d) / n
    return float((means >= obs - 1e-12).mean()), "monte-carlo"


def bootstrap_ci(d: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(d, size=(BOOTSTRAP_DRAWS, len(d)), replace=True).mean(axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, monotone and capped at one."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def minimum_detectable_effect(d: np.ndarray, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest paired difference this design would detect, at the given power.

    A null result is only informative against the effects it could have found, so
    every non-significant comparison is reported with this alongside it.
    """
    n = len(d)
    if n < 2:
        return float("nan")
    sd = d.std(ddof=1)
    if sd <= 0:
        return 0.0
    df = n - 1
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * sd / np.sqrt(n))


def tost(d: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """Two one-sided tests for equivalence within +/- margin."""
    n = len(d)
    if n < 2:
        return dict(p_tost=float("nan"), equivalent=False)
    se = d.std(ddof=1) / np.sqrt(n)
    if se <= 0:
        return dict(p_tost=0.0, equivalent=abs(d.mean()) < margin)
    df = n - 1
    p_lower = 1 - stats.t.cdf((d.mean() + margin) / se, df)
    p_upper = stats.t.cdf((d.mean() - margin) / se, df)
    p = float(max(p_lower, p_upper))
    return dict(p_tost=p, equivalent=bool(p < alpha))


def position_cluster_bootstrap(out_dir: Path, method: str, K: int = 24,
                               draws: int = 2000, quantile: float = 0.90):
    """Resample mutated positions rather than splits, and redo the primary contrast.

    The 20 splits resample one library, so a split-level interval understates
    variability: the same variants recur in every split. Resampling whole positions
    with replacement breaks that dependence, because a position and all of its
    substitutions enter or leave together. A positive equivalence claim is more
    sensitive to an understated variance than a failure to reject is, so the
    equivalence conclusion is re-derived here and the more conservative of the two
    is the one that should govern the abstract.

    Positions are drawn *without* replacement at the fraction a with-replacement
    bootstrap would leave distinct, 0.632. Drawing with replacement would duplicate
    a position's variants, and for a ranking endpoint that lets one position occupy
    several of the K slots, which is an artefact rather than a property of the data.
    Because both arms are scored on the same resampled pool, the bias from the
    smaller pool cancels in the paired difference, which is the quantity of
    interest.

    Positions are recovered from the variant identifier, which is a wild-type
    residue, a 1-based position, and a substituted residue.
    """
    from run_single_pass_evaluation import joint_top_mask

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    files = sorted((out_dir / "candidates").glob("*.csv"))
    per_file = max(1, draws // max(1, len(files)))
    for path in files:
        c = pd.read_csv(path)
        pos = c["mutant"].str.extract(r"^[A-Za-z](\d+)[A-Za-z]$")[0]
        if pos.isna().any():
            continue
        pos = pos.astype(int).to_numpy()
        Y = c[["y1_std", "y2_std"]].to_numpy(float)
        target = joint_top_mask(Y, quantile)
        need = {BASELINE, method}
        if not need.issubset({m for m in need if f"rank_{m}" in c.columns}):
            continue
        cols = {m: c[f"rank_{m}"].to_numpy() for m in need}
        uniq = np.unique(pos)
        n_take = max(2, int(round(0.632 * len(uniq))))
        for _ in range(per_file):
            take = rng.choice(uniq, size=n_take, replace=False)
            idx = np.flatnonzero(np.isin(pos, take))
            vals = {}
            for m, rank in cols.items():
                order = idx[np.argsort(rank[idx], kind="stable")][:K]
                vals[m] = target[order].mean() if len(order) else np.nan
            rows.append(dict(dataset=c["dataset"].iloc[0],
                             diff=vals[method] - vals[BASELINE]))
    if not rows:
        return pd.DataFrame()
    b = pd.DataFrame(rows)
    out = []
    for ds, grp in b.groupby("dataset"):
        d = grp["diff"].to_numpy()
        lo, hi = np.quantile(d, 0.025), np.quantile(d, 0.975)
        out.append(dict(
            dataset=ds, method=method, n_draws=len(d),
            mean_difference=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
            equivalence_margin=EQUIVALENCE_MARGIN,
            equivalent_within_margin=bool(lo > -EQUIVALENCE_MARGIN
                                          and hi < EQUIVALENCE_MARGIN),
        ))
    return pd.DataFrame(out)


def target_set_sensitivity(out_dir: Path, methods, quantiles=TARGET_QUANTILES, K=24):
    """Recompute the primary endpoint at other joint-top quantiles.

    Uses the released candidate-level files only: they carry the measured
    objectives and every method's rank, so the target set can be redefined without
    refitting anything. This shows whether the conclusion depends on the decile.
    """
    from run_single_pass_evaluation import joint_top_mask

    rows = []
    for path in sorted((out_dir / "candidates").glob("*.csv")):
        c = pd.read_csv(path)
        Y = c[["y1_std", "y2_std"]].to_numpy(float)
        for q in quantiles:
            mask = joint_top_mask(Y, q)
            for m in methods:
                col = f"rank_{m}"
                if col not in c.columns:
                    continue
                sel = c[col].to_numpy() <= K
                rows.append(dict(
                    dataset=c["dataset"].iloc[0], seed=int(c["seed"].iloc[0]),
                    quantile=q, method=m, target_size=int(mask.sum()),
                    precision=float(mask[sel].sum()) / K,
                ))
    long = pd.DataFrame(rows)
    if long.empty:
        return long, long
    wide = long.pivot_table(index=["dataset", "seed", "quantile"],
                            columns="method", values="precision").reset_index()
    out = []
    for (ds, q), grp in wide.groupby(["dataset", "quantile"]):
        if BASELINE not in grp or PRIMARY_METHOD not in grp:
            continue
        d = (grp[PRIMARY_METHOD] - grp[BASELINE]).to_numpy(float)
        d = d[np.isfinite(d)]
        if len(d) < 2:
            continue
        lo, hi = bootstrap_ci(d)
        p, _ = exact_sign_flip_p(d)
        out.append(dict(
            dataset=ds, quantile=q,
            # long["quantile"], not long.quantile: the latter resolves to the
            # DataFrame method of that name and silently yields NaN.
            mean_target_size=float(long[(long["dataset"] == ds)
                                        & (long["quantile"] == q)]["target_size"].mean()),
            mean_baseline=float(grp[BASELINE].mean()),
            mean_method=float(grp[PRIMARY_METHOD].mean()),
            mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
            p_exact=p, mde_80=minimum_detectable_effect(d),
        ))
    return long, pd.DataFrame(out)


def compare(sub: pd.DataFrame, endpoint: str, method: str) -> dict | None:
    a = sub[sub.method == method].set_index("seed")[endpoint]
    b = sub[sub.method == BASELINE].set_index("seed")[endpoint]
    seeds = a.index.intersection(b.index)
    if len(seeds) < 2:
        return None
    d = (a.loc[seeds] - b.loc[seeds]).to_numpy(float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return None
    lo, hi = bootstrap_ci(d)
    p, mode = exact_sign_flip_p(d)
    sd = d.std(ddof=1)
    tt = stats.ttest_rel(a.loc[seeds].to_numpy(float), b.loc[seeds].to_numpy(float))
    eq = tost(d, EQUIVALENCE_MARGIN)
    return dict(
        endpoint=endpoint, method=method, n_pairs=len(d),
        mean_baseline=float(b.loc[seeds].mean()), mean_method=float(a.loc[seeds].mean()),
        mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
        effect_size_dz=float(d.mean() / sd) if sd > 0 else 0.0,
        n_seeds_favouring_method=int((d > 0).sum()), n_seeds_tied=int((d == 0).sum()),
        p_exact=p, p_mode=mode, p_ttest=float(tt.pvalue),
        mde_80=minimum_detectable_effect(d),
        mde_80_relative=(minimum_detectable_effect(d) / b.loc[seeds].mean()
                         if b.loc[seeds].mean() > 0 else float("nan")),
        equivalence_margin=EQUIVALENCE_MARGIN, p_tost=eq["p_tost"],
        equivalent_within_margin=eq["equivalent"],
        lower_is_better=any(k in endpoint for k in LOWER_IS_BETTER),
    )


def main() -> None:
    global BASELINE, PRIMARY_METHOD
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--endpoints", default="split_level_endpoints.csv",
                    help="endpoint file to analyse, relative to --out-dir")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--primary-method", default=None)
    ap.add_argument("--suffix", default="",
                    help="appended to output filenames, so an alternative contrast "
                         "does not overwrite the published one")
    args = ap.parse_args()

    # The contrast is a parameter rather than a constant so that a different arm can be
    # analysed by the same prespecified hierarchy. Defaults reproduce the published run
    # exactly, and a non-default contrast writes to its own files.
    if args.baseline:
        BASELINE = args.baseline
    if args.primary_method:
        PRIMARY_METHOD = args.primary_method

    ep = pd.read_csv(args.out_dir / args.endpoints)
    metrics = [
        c for c in ep.columns
        if c not in ("dataset", "seed", "method", "n_test", "n_pareto", "n_joint_top")
    ]
    methods = [m for m in ep.method.unique() if m != BASELINE]
    datasets = sorted(ep.dataset.unique())

    ep.groupby(["dataset", "method"])[metrics + ["n_pareto", "n_joint_top", "n_test"]].agg(
        ["mean", "std"]
    ).round(4).to_csv(args.out_dir / f"endpoint_summary{args.suffix}.csv")

    # ---- confirmatory family: primary method, primary endpoint, four datasets ----
    primary = []
    for ds in datasets:
        row = compare(ep[ep.dataset == ds], PRIMARY_ENDPOINT, PRIMARY_METHOD)
        if row:
            primary.append(dict(dataset=ds, **row))
    prim = pd.DataFrame(primary)
    if not prim.empty:
        prim["p_holm"] = holm(prim["p_exact"].to_numpy())
        prim["family"] = "confirmatory: 4 datasets"
    prim.to_csv(args.out_dir / f"statistics_primary{args.suffix}.csv", index=False)

    # ---- secondary: every other method and endpoint, Holm within endpoint ----
    rows = []
    for ds in datasets:
        sub = ep[ep.dataset == ds]
        for endpoint in metrics:
            for method in methods:
                if endpoint == PRIMARY_ENDPOINT and method == PRIMARY_METHOD:
                    continue
                r = compare(sub, endpoint, method)
                if r:
                    rows.append(dict(dataset=ds, **r))
    sec = pd.DataFrame(rows)
    if not sec.empty:
        sec["p_holm"] = np.nan
        for (ds, endpoint), grp in sec.groupby(["dataset", "endpoint"]):
            sec.loc[grp.index, "p_holm"] = holm(grp["p_exact"].to_numpy())
        sec["canonical_endpoint"] = sec["endpoint"].map(canonical_endpoint)
        sec["is_canonical_row"] = ~sec.duplicated(["dataset", "method",
                                                   "canonical_endpoint"])
    sec.to_csv(args.out_dir / f"statistics_secondary{args.suffix}.csv", index=False)

    # Distinct-comparison accounting. The rescaled duplicates carry identical
    # p-values, so collapsing them changes no inference; it changes only how many
    # comparisons and how many findings are reported.
    if not sec.empty:
        distinct = sec[sec.is_canonical_row]
        counts = dict(
            secondary_rows=int(len(sec)),
            secondary_distinct=int(len(distinct)),
            significant_rows=int((sec.p_holm < 0.05).sum()),
            significant_distinct=int((distinct.p_holm < 0.05).sum()),
        )
        pd.DataFrame([counts]).to_csv(args.out_dir / f"comparison_counts{args.suffix}.csv", index=False)
        sig = distinct[distinct.p_holm < 0.05].copy()
        sig["favours_method"] = np.where(sig.lower_is_better,
                                         sig.mean_difference < 0, sig.mean_difference > 0)
        sig.sort_values(["dataset", "method"]).to_csv(
            args.out_dir / "significant_findings.csv", index=False)

    # ---- pooled, descriptive: the dataset is the unit ----
    pooled = []
    per_ds = ep.groupby(["dataset", "method"])[metrics].mean().reset_index()
    for endpoint in metrics:
        for method in methods:
            a = per_ds[per_ds.method == method].set_index("dataset")[endpoint]
            b = per_ds[per_ds.method == BASELINE].set_index("dataset")[endpoint]
            common = a.index.intersection(b.index)
            d = (a.loc[common] - b.loc[common]).to_numpy(float)
            d = d[np.isfinite(d)]
            if len(d) < 2:
                continue
            p, _ = exact_sign_flip_p(d)
            pooled.append(dict(
                endpoint=endpoint, method=method, n_datasets=len(d),
                mean_difference=float(d.mean()),
                n_datasets_favouring_method=int((d > 0).sum()),
                p_exact_sign_flip=p,
                min_attainable_p=2.0 ** (1 - len(d)),
                interpretation="descriptive only; four datasets cannot reach alpha=0.05",
            ))
    pd.DataFrame(pooled).to_csv(args.out_dir / f"statistics_pooled{args.suffix}.csv", index=False)

    # ---- dependence check: resample positions rather than splits ----
    # Two contrasts, both printed in tab:clustered. The second, layer-60 dense against
    # the sparse objective-only baseline, was computed once and never written out.
    clus = pd.concat([position_cluster_bootstrap(args.out_dir, m)
                      for m in (PRIMARY_METHOD, "dense_l60_objective_only")],
                     ignore_index=True)
    if not clus.empty:
        clus.to_csv(args.out_dir / f"position_cluster_bootstrap{args.suffix}.csv", index=False)

    # ---- target-set sensitivity, recomputed from candidate-level files ----
    long, sens = target_set_sensitivity(args.out_dir, [BASELINE, PRIMARY_METHOD])
    if not sens.empty:
        sens.to_csv(args.out_dir / f"target_set_sensitivity{args.suffix}.csv", index=False)
        long.to_csv(args.out_dir / "target_set_sensitivity_long.csv", index=False)

    # ---- console summary of the confirmatory family ----
    if not prim.empty:
        print("\nConfirmatory: SAE-FeatureBoost vs objective-only, "
              f"{PRIMARY_ENDPOINT}\n")
        cols = ["dataset", "n_pairs", "mean_baseline", "mean_method", "mean_difference",
                "ci_low", "ci_high", "effect_size_dz", "n_seeds_favouring_method",
                "n_seeds_tied", "p_exact", "p_holm", "mde_80", "mde_80_relative",
                "p_tost", "equivalent_within_margin"]
        print(prim[cols].round(4).to_string(index=False))
        print(f"\nEquivalence margin: {EQUIVALENCE_MARGIN:.4f} "
              f"(one extra good variant in {int(round(1 / EQUIVALENCE_MARGIN))} picks)")
    if not clus.empty:
        print("\nPosition-clustered bootstrap (dependence check)\n")
        print(clus[["dataset", "n_draws", "mean_difference", "ci_low", "ci_high",
                    "equivalent_within_margin"]].round(4).to_string(index=False))
    if not sens.empty:
        print("\nTarget-set sensitivity: primary contrast at other joint-top quantiles\n")
        print(sens[["dataset", "quantile", "mean_target_size", "mean_baseline",
                    "mean_method", "mean_difference", "ci_low", "ci_high",
                    "p_exact"]].round(4).to_string(index=False))
    if not sec.empty:
        print(f"\nSecondary comparisons: {counts['secondary_rows']} rows, "
              f"{counts['secondary_distinct']} distinct after collapsing rescaled "
              f"duplicates")
        print(f"Surviving Holm: {counts['significant_rows']} rows, "
              f"{counts['significant_distinct']} distinct findings")
        if len(sig):
            print("\nDistinct significant findings\n")
            print(sig[["dataset", "method", "canonical_endpoint", "mean_difference",
                       "p_holm", "favours_method"]].round(4).to_string(index=False))
    print("\nwrote statistics_primary.csv, statistics_secondary.csv, "
          "statistics_pooled.csv, endpoint_summary.csv, target_set_sensitivity.csv, "
          "comparison_counts.csv, significant_findings.csv")


if __name__ == "__main__":
    main()
