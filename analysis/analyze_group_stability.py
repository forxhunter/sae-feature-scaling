#!/usr/bin/env python3
"""Do the coefficient-sign feature groups reproduce across resampling?

The manuscript previously argued from group *size* reproducibility that membership
was stable. Size reproducibility does not imply membership reproducibility, and
this script measures the latter directly.

For every library it rebuilds the same 20 partitions the main evaluation used,
refits the objective predictors, derives the four groups, and reports:

* pairwise Jaccard overlap of group membership across split pairs;
* a size-matched chance baseline drawn from the features that ever activate on the
  library, so the enrichment over chance is anchored rather than asserted;
* Pearson correlation of the fitted coefficient vectors across split pairs, which
  the Methods promise but the first analysis never reported;
* the same quantities across the whole ridge penalty grid, which tests the
  hypothesis that the heavy penalties selected on validation shrink coefficients
  into a near-degenerate set and so destabilise membership. The sweep refutes it:
  overlap rises with the penalty rather than falling.

Membership is compared using **global dictionary indices**. Each split drops its
own set of zero-variance features, so a position in one split's filtered matrix
denotes a different feature in another; overlap computed on those local positions
is meaningless and comes out near chance regardless of the true agreement.

Splits, standardization, and group definitions are taken from
``run_single_pass_evaluation`` so that the numbers describe the analysis actually
reported and not a re-implementation of it, and group sizes are cross-checked
against ``feature_groups.csv`` so the two cannot describe different operating
points.

Outputs: ``group_stability.csv``, ``group_stability_by_penalty.csv``,
``coefficient_correlation.csv``.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from run_single_pass_evaluation import (
    ALPHA_GRID,
    DATASETS,
    SEEDS,
    TAU_QUANTILE_GRID,
    TRAIN_FRAC,
    VAL_FRAC,
    RidgePath,
    group_indices,
    load_dataset,
    standardize,
)

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
GROUPS = ("shared_positive", "shared_negative", "antagonistic")
N_CHANCE_DRAWS = 200


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return float("nan")
    return len(a & b) / len(a | b)


def chance_jaccard(sizes, pool_size, rng, n_draws=N_CHANCE_DRAWS):
    """Expected overlap for size-matched random subsets of the active pool."""
    sizes = [s for s in sizes if s > 0]
    if len(sizes) < 2 or pool_size <= 0:
        return float("nan")
    vals = []
    for _ in range(n_draws):
        i, j = rng.integers(0, len(sizes), 2)
        a = set(rng.choice(pool_size, min(sizes[i], pool_size), replace=False).tolist())
        b = set(rng.choice(pool_size, min(sizes[j], pool_size), replace=False).tolist())
        vals.append(jaccard(a, b))
    return float(np.mean(vals))


def fit_split(data, seed):
    """Rebuild one split exactly as the main evaluation does, and fit the path."""
    n = data["n"]
    perm = np.random.default_rng(seed).permutation(n)
    n_tr, n_va = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    idx_tr, idx_va = perm[:n_tr], perm[n_tr : n_tr + n_va]

    Yraw = data["Y"]
    mu, sd = Yraw[idx_tr].mean(axis=0), Yraw[idx_tr].std(axis=0)
    Y = np.column_stack([standardize(Yraw[:, q], mu[q], sd[q]) for q in range(2)])

    X = data["sae"]
    fmu = X[idx_tr].mean(axis=0)
    fsd = X[idx_tr].std(axis=0)
    live = np.flatnonzero(fsd > 0)
    Z = (X[:, live] - fmu[live]) / fsd[live]
    return RidgePath(Z[idx_tr]), Y[idx_tr], Y[idx_va], Z[idx_va], live


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    diag = pd.read_csv(args.out_dir / "sae_diagnostics_library.csv").set_index("dataset")
    # Penalties are selected per split and per objective by the evaluation, so the
    # operating point is a pair of penalties that varies by split. Using a single
    # summary penalty instead would describe a configuration the method never ran
    # and would not reproduce the group sizes in feature_groups.csv.
    selected = pd.read_csv(args.out_dir / "model_selection.csv")
    selected = selected[selected.method == "sae_featureboost"]
    alpha_by_split = {
        (r.dataset, int(r.seed)): (float(r.alpha_obj1), float(r.alpha_obj2))
        for r in selected.itertuples()
    }

    rows, rows_pen, rows_corr = [], [], []
    for ds in args.datasets:
        data = load_dataset(ds, ROOT / "outputs/part2/manifests",
                            ROOT / "outputs/part2/stores", args.out_dir)
        data["sae"] = data["sae"].toarray()
        pool = int(diag.loc[ds, "n_features_ever_active"])

        # coefficients[alpha][seed] = (w1, w2, live); the sentinel key "selected"
        # holds the per-split operating point the evaluation actually used.
        coefs = {a: {} for a in ALPHA_GRID}
        coefs["selected"] = {}
        for seed in args.seeds:
            path, Ytr, Yva, Zva, live = fit_split(data, seed)
            for alpha in ALPHA_GRID:
                w1 = path.coef(Ytr[:, 0], alpha)
                w2 = path.coef(Ytr[:, 1], alpha)
                coefs[alpha][seed] = (w1, w2, live)
            a1, a2 = alpha_by_split[(ds, seed)]
            coefs["selected"][seed] = (path.coef(Ytr[:, 0], a1),
                                       path.coef(Ytr[:, 1], a2), live)
            print(f"  [{ds}] seed {seed} fitted (selected alphas {a1:g}, {a2:g})", flush=True)

        rng = np.random.default_rng(4242)
        for alpha in list(ALPHA_GRID) + ["selected"]:
            for tq in TAU_QUANTILE_GRID:
                members = {g: {} for g in GROUPS}
                for seed, (w1, w2, live) in coefs[alpha].items():
                    tau = float(np.quantile(np.abs(np.concatenate([w1, w2])), tq))
                    sp, sn, a_i, _ = group_indices(w1, w2, tau)
                    # Map back to global feature ids so splits are comparable.
                    for g, idx in zip(GROUPS, (sp, sn, a_i)):
                        members[g][seed] = set(live[idx].tolist())
                for g in GROUPS:
                    sets = [members[g][s] for s in args.seeds]
                    js = [jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
                    js = [j for j in js if np.isfinite(j)]
                    sizes = [len(s) for s in sets]
                    ch = chance_jaccard(sizes, pool, rng)
                    rec = dict(
                        dataset=ds, alpha=str(alpha), tau_quantile=tq, group=g,
                        mean_size=float(np.mean(sizes)),
                        mean_jaccard=float(np.mean(js)) if js else float("nan"),
                        min_jaccard=float(np.min(js)) if js else float("nan"),
                        max_jaccard=float(np.max(js)) if js else float("nan"),
                        chance_jaccard=ch,
                        enrichment=(float(np.mean(js)) / ch) if (js and ch and ch > 0) else float("nan"),
                        n_pairs=len(js),
                        is_selected_alpha=(alpha == "selected"),
                    )
                    rows_pen.append(rec)
                    if alpha == "selected":
                        rows.append(rec)

        # Coefficient correlation across split pairs, at the operating point.
        w_at = coefs["selected"]
        for (s1, s2) in itertools.combinations(args.seeds, 2):
            w1a, w2a, live_a = w_at[s1]
            w1b, w2b, live_b = w_at[s2]
            common, ia, ib = np.intersect1d(live_a, live_b, return_indices=True)
            for q, (va, vb) in enumerate([(w1a[ia], w1b[ib]), (w2a[ia], w2b[ib])], start=1):
                rows_corr.append(dict(
                    dataset=ds, alpha="selected", objective=q, seed_a=s1, seed_b=s2,
                    n_common_features=len(common),
                    pearson_r=float(np.corrcoef(va, vb)[0, 1]),
                ))
        del data, coefs

    # The operating-point group sizes must agree with what the evaluation recorded.
    # If they do not, the two files describe different penalties and neither the
    # sizes nor the overlap can be quoted alongside the other.
    fg = pd.read_csv(args.out_dir / "feature_groups.csv")
    if "representation" in fg.columns:
        fg = fg[fg.representation == "sae"]
    got = pd.DataFrame(rows)
    for r in got.itertuples():
        col = {"shared_positive": "n_shared_positive",
               "shared_negative": "n_shared_negative",
               "antagonistic": "n_antagonistic"}[r.group]
        want = fg[(fg.dataset == r.dataset) & (fg.tau_quantile == r.tau_quantile)][col].mean()
        if not np.isclose(r.mean_size, want, atol=0.05):
            raise RuntimeError(
                f"{r.dataset}/{r.group} at tau={r.tau_quantile}: stability analysis "
                f"gives mean size {r.mean_size:.2f} but feature_groups.csv records "
                f"{want:.2f}. The two are not at the same operating point."
            )
    print("[check] group sizes agree with feature_groups.csv", flush=True)

    got.to_csv(args.out_dir / "group_stability.csv", index=False)
    pd.DataFrame(rows_pen).to_csv(args.out_dir / "group_stability_by_penalty.csv", index=False)
    pd.DataFrame(rows_corr).to_csv(args.out_dir / "coefficient_correlation.csv", index=False)

    d = got
    print("\nMembership overlap at the selected penalty, tau = 0.90\n")
    view = d[(d.tau_quantile == TAU_QUANTILE_GRID[0])]
    print(view[["dataset", "group", "mean_size", "mean_jaccard",
                "chance_jaccard", "enrichment"]].round(4).to_string(index=False))
    c = pd.DataFrame(rows_corr)
    print("\nCoefficient correlation across split pairs\n")
    print(c.groupby(["dataset", "objective"]).pearson_r.agg(["mean", "min", "max"])
          .round(3).to_string())
    print("\nwrote group_stability.csv, group_stability_by_penalty.csv, "
          "coefficient_correlation.csv")


if __name__ == "__main__":
    main()
