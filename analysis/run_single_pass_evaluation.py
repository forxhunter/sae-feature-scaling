#!/usr/bin/env python3
"""Authoritative single-pass reranking evaluation for SAE-FeatureBoost.

Implements the modular Methods sections verbatim on the verified v14 inputs:
``outputs/part2/manifests/{ds}.csv`` and the position-resolved feature stores
``outputs/part2/stores/{ds}__{sae,dense}_pos.pt``.

Everything downstream of the stores is recomputed here. No number is inherited
from an earlier draft or from the v15_boost directory; see
``2026-07-31_implementation_audit.md`` for why those were rejected.

Protocol
--------
* Repeated random 70/15/15 train/validation/test partitions from fixed seeds.
* Objectives oriented so larger is better, standardized on the training
  partition, then applied to validation and test.
* Activations centred and scaled on the training partition. Zero-variance
  features are dropped and the event is logged.
* Ridge objective predictors fitted on training data only, penalty chosen by
  validation R^2 from a prespecified grid. Solved through an eigendecomposition
  of the training Gram matrix so the whole penalty grid costs one factorisation.
* Feature groups derived from the fitted training coefficients. Shared-positive
  is strictly positive for both objectives; shared-negative is a separate group.
* Group scores are unweighted means of training-standardized activations.
* Utility weights and the coefficient threshold chosen on validation only.
* Every test candidate scored once, ranked by decreasing utility, ties broken
  deterministically.

Outputs (all under ``outputs/``)
-------------------------------
``splits/{ds}__seed{S}.csv``            partition of every variant
``candidates/{ds}__seed{S}.csv``        candidate-level test-set record
``split_level_endpoints.csv``           one row per dataset, seed, method
``model_selection.csv``                 chosen penalties, weights, thresholds
``feature_groups.csv``                  group sizes and stability inputs
``prediction_quality.csv``              R2, MAE, RMSE, Spearman per objective
``run_config.json``                     resolved configuration and provenance
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")

DATASETS = ["oxda", "kras", "pten", "rbd"]
SEEDS = list(range(20))
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15

# Prespecified grids. Every value is fixed before any test outcome is read.
ALPHA_GRID = [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5]
TAU_QUANTILE_GRID = [0.90, 0.95, 0.99]
LAMBDA_GROUP_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
LAMBDA_PLM_GRID = [0.0, 0.25, 0.5, 1.0]

# Assay budgets. K_PRIMARY is a quarter of a 96-well plate, a realistic
# confirmatory batch and 2.5--5.4% of a test library.
K_PRIMARY = 24

# Scaling of the feature columns before the ridge fits and the group scores. "z" is the
# convention of the reported analysis and the default; main() sets the others from --scaling.
SCALING = "z"


def scale_divisor(fsd_live, scaling):
    """Divisor of each live column: its training SD (z), 1 (center), or the SD floored at
    the 25th percentile of the live SDs (floor0.25)."""
    if scaling == "z":
        return fsd_live
    if scaling == "center":
        return np.ones_like(fsd_live)
    if scaling == "floor0.25":
        return np.maximum(fsd_live, np.quantile(fsd_live, 0.25))
    raise ValueError(scaling)
K_GRID = [12, 24, 48, 96]

# Primary target set: variants at or above this quantile of BOTH test objectives.
# The strict empirical Pareto set is retained as a secondary target, but it is far
# too small to be a primary endpoint: for n points in two dimensions its expected
# size is the harmonic number H_n, so a 15% test split yields 2--7 nondominated
# variants and precision at any usable budget is capped near 7%. See
# 2026-07-31_endpoint_decision.md.
JOINT_TOP_QUANTILE = 0.90

N_RANDOM_DRAWS = 5  # size-matched random sparse control, per split

METHODS = [
    "objective_only",
    "sae_featureboost",
    "random_sparse",
    "shuffled_group",
    "shared_negative",
    "dense_matched",
    "dense_l60_matched",
    # Objective-only arms on each dense representation. Without these the dense
    # arms change the representation and add group terms at once, so no contrast
    # isolates the representation on its own.
    "dense_objective_only",
    "dense_l60_objective_only",
    "antagonistic_reward",
    "coefficient_weighted",
    "objective_plus_plm",
    "sae_featureboost_plus_plm",
]

# Representations. "dense" is the final-layer activation stored by the original
# extraction; "dense_l60" is the layer-matched control taken from the same layer
# the SAE encodes, so that a sparse-against-dense comparison does not also vary
# depth. Both are position-resolved at the mutated residue.
REPRESENTATIONS = ["sae", "dense", "dense_l60"]


# --------------------------------------------------------------------------
# Ridge through one eigendecomposition of the training Gram matrix
# --------------------------------------------------------------------------
class RidgePath:
    """Exact ridge solutions for a whole penalty grid from one factorisation.

    Uses the primal Gram matrix when features are fewer than samples and the
    dual kernel otherwise, so the factorised matrix is always min(n, p) square.
    Inputs must already be centred; no intercept is fitted.
    """

    def __init__(self, X: np.ndarray):
        self.X = X
        n, p = X.shape
        self.dual = p > n
        M = X @ X.T if self.dual else X.T @ X
        M = np.asarray(M, dtype=np.float64)
        M = (M + M.T) / 2.0
        self.evals, self.evecs = np.linalg.eigh(M)
        self.evals = np.clip(self.evals, 0.0, None)

    def coef(self, y: np.ndarray, alpha: float) -> np.ndarray:
        if self.dual:
            # w = X^T (K + aI)^-1 y
            z = self.evecs.T @ y
            c = self.evecs @ (z / (self.evals + alpha))
            return self.X.T @ c
        # w = (G + aI)^-1 X^T y
        z = self.evecs.T @ (self.X.T @ y)
        return self.evecs @ (z / (self.evals + alpha))


# --------------------------------------------------------------------------
# Multi-objective helpers
# --------------------------------------------------------------------------
def pareto_mask(Y: np.ndarray) -> np.ndarray:
    """Boolean mask of nondominated rows of Y, both columns maximized.

    A point is dominated when another point is at least as good in both
    objectives and strictly better in at least one.
    """
    order = np.lexsort((-Y[:, 1], -Y[:, 0]))
    keep = np.zeros(len(Y), dtype=bool)
    best_y2 = -np.inf
    i = 0
    while i < len(order):
        j = i
        # Rows sharing an objective-1 value are resolved together, otherwise a
        # tie on objective 1 would let a worse point survive on strict ordering.
        while j + 1 < len(order) and Y[order[j + 1], 0] == Y[order[i], 0]:
            j += 1
        block = order[i : j + 1]
        block_max = Y[block, 1].max()
        if block_max > best_y2:
            for idx in block:
                if Y[idx, 1] == block_max:
                    keep[idx] = True
            best_y2 = block_max
        i = j + 1
    return keep


def hypervolume2d(Y: np.ndarray, ref: np.ndarray) -> float:
    """Dominated hypervolume of Y relative to a lower-left reference point."""
    if len(Y) == 0:
        return 0.0
    pts = Y[(Y[:, 0] > ref[0]) & (Y[:, 1] > ref[1])]
    if len(pts) == 0:
        return 0.0
    pts = pts[pareto_mask(pts)]
    pts = pts[np.argsort(-pts[:, 0])]
    hv, prev = 0.0, ref[1]
    for a, b in pts:
        if b > prev:
            hv += (a - ref[0]) * (b - prev)
            prev = b
    return float(hv)


def epsilon_additive(S: np.ndarray, P: np.ndarray) -> float:
    """Additive epsilon indicator: how far S must shift to cover P. Lower is better."""
    if len(S) == 0 or len(P) == 0:
        return float("nan")
    # For each target p, the cheapest s is the one minimising the worst shortfall.
    shortfall = np.maximum(P[:, None, 0] - S[None, :, 0], P[:, None, 1] - S[None, :, 1])
    return float(shortfall.min(axis=1).max())


def standardize(v: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return np.zeros_like(v) if sd <= 0 else (v - mu) / sd


# --------------------------------------------------------------------------
# Per-split analysis
# --------------------------------------------------------------------------
@dataclass
class SplitArtifacts:
    endpoints: list = field(default_factory=list)
    selection: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def fit_representation(Xtr, Xva, Xte, Ytr, Yva, alpha_grid):
    """Fit both objective predictors on one representation, tuning on validation."""
    path = RidgePath(Xtr)
    coefs, chosen, val_scores = [], [], []
    for q in range(2):
        best = None
        for alpha in alpha_grid:
            w = path.coef(Ytr[:, q], alpha)
            pv = Xva @ w
            ss_res = float(((Yva[:, q] - pv) ** 2).sum())
            ss_tot = float(((Yva[:, q] - Yva[:, q].mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("-inf")
            if best is None or r2 > best[0]:
                best = (r2, alpha, w)
        val_scores.append(best[0])
        chosen.append(best[1])
        coefs.append(best[2])
    W = np.column_stack(coefs)
    return W, chosen, val_scores, (Xtr @ W, Xva @ W, Xte @ W)


def group_indices(w1, w2, tau):
    sp_idx = np.flatnonzero((w1 > tau) & (w2 > tau))
    sn_idx = np.flatnonzero((w1 < -tau) & (w2 < -tau))
    a_idx = np.flatnonzero(((w1 > tau) & (w2 < -tau)) | ((w1 < -tau) & (w2 > tau)))
    big1, big2 = np.abs(w1) > tau, np.abs(w2) > tau
    os_idx = np.flatnonzero(big1 ^ big2)
    return sp_idx, sn_idx, a_idx, os_idx


def group_score(X, idx, weights=None):
    if len(idx) == 0:
        return np.zeros(X.shape[0])
    if weights is None:
        return X[:, idx].mean(axis=1)
    wa = np.abs(weights[idx])
    tot = wa.sum()
    if tot <= 0:
        return np.zeros(X.shape[0])
    return (X[:, idx] @ wa) / tot


def rank_candidates(utility, tie_keys):
    """Deterministic descending order: utility, then the prespecified tie chain."""
    keys = [np.asarray(k) for k in reversed(tie_keys)] + [np.asarray(utility)]
    return np.lexsort(keys)[::-1]


def joint_top_mask(Y: np.ndarray, q: float) -> np.ndarray:
    """Variants at or above the q-quantile of both objectives."""
    thr = np.quantile(Y, q, axis=0)
    return (Y[:, 0] >= thr[0]) & (Y[:, 1] >= thr[1])


def endpoints_for(order, Y_test, pareto_idx, joint_idx, ref, ks):
    out = {}
    P = Y_test[pareto_idx]
    pareto_set = set(pareto_idx.tolist())
    joint_set = set(joint_idx.tolist())
    for K in ks:
        sel = order[:K]
        joint_hit = sum(1 for i in sel if i in joint_set)
        out[f"joint_recovered_at_{K}"] = joint_hit
        out[f"joint_precision_at_{K}"] = joint_hit / K
        out[f"joint_recall_at_{K}"] = joint_hit / len(joint_idx) if len(joint_idx) else float("nan")
        hit = sum(1 for i in sel if i in pareto_set)
        out[f"recovered_at_{K}"] = hit
        out[f"precision_at_{K}"] = hit / K
        out[f"recall_at_{K}"] = hit / len(pareto_idx) if len(pareto_idx) else float("nan")
        out[f"hypervolume_at_{K}"] = hypervolume2d(Y_test[sel], ref)
        out[f"epsilon_at_{K}"] = epsilon_additive(Y_test[sel], P)
    return out


def run_split(ds, seed, data, plm, art: SplitArtifacts, out_dirs):
    n = data["n"]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr, n_va = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    idx_tr, idx_va, idx_te = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

    part = np.empty(n, dtype=object)
    part[idx_tr], part[idx_va], part[idx_te] = "train", "val", "test"
    pd.DataFrame({"dataset": ds, "seed": seed, "mutant": data["keys"], "partition": part}).to_csv(
        out_dirs["splits"] / f"{ds}__seed{seed}.csv", index=False
    )

    # Objectives: standardize on training only.
    Yraw = data["Y"]
    mu, sd = Yraw[idx_tr].mean(axis=0), Yraw[idx_tr].std(axis=0)
    for q in range(2):
        if sd[q] <= 0:
            art.notes.append(f"{ds} seed{seed}: objective {q} has zero training SD")
    Y = np.column_stack([standardize(Yraw[:, q], mu[q], sd[q]) for q in range(2)])
    Ytr, Yva, Yte = Y[idx_tr], Y[idx_va], Y[idx_te]

    reps = {}
    for rep in [r for r in REPRESENTATIONS if data.get(r) is not None]:
        Xall = data[rep]
        fmu = np.asarray(Xall[idx_tr].mean(axis=0)).ravel()
        fsd = np.asarray(Xall[idx_tr].std(axis=0)).ravel()
        live = fsd > 0
        if not live.all():
            art.notes.append(
                f"{ds} seed{seed} {rep}: dropped {int((~live).sum())} zero-variance features"
            )
        Z = (np.asarray(Xall[:, live]) - fmu[live]) / scale_divisor(fsd[live], SCALING)
        W, alphas, vscores, (Ptr, Pva, Pte) = fit_representation(
            Z[idx_tr], Z[idx_va], Z[idx_te], Ytr, Yva, ALPHA_GRID
        )
        reps[rep] = dict(Z=Z, W=W, alphas=alphas, vscores=vscores, P=(Ptr, Pva, Pte), live=live)
        for q in range(2):
            pt = Pte[:, q]
            resid = Yte[:, q] - pt
            ss_tot = float(((Yte[:, q] - Yte[:, q].mean()) ** 2).sum())
            art.quality.append(
                dict(
                    dataset=ds, seed=seed, representation=rep, objective=q + 1,
                    alpha=alphas[q], val_r2=vscores[q],
                    test_r2=1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else float("nan"),
                    test_mae=float(np.abs(resid).mean()),
                    test_rmse=float(np.sqrt((resid**2).mean())),
                    test_spearman=float(spearmanr(Yte[:, q], pt).statistic),
                )
            )

    # Reference point is fixed from training before any test scoring. Target sets
    # are outcome-defined within the test partition and are read only after each
    # ranked list has been fixed.
    ref = Y[idx_tr].min(axis=0)
    pareto_idx = np.flatnonzero(pareto_mask(Yte))
    joint_idx = np.flatnonzero(joint_top_mask(Yte, JOINT_TOP_QUANTILE))

    # PLM plausibility penalty, standardized on training candidates.
    plm_all = plm if plm is not None else np.zeros(n)
    pl_mu, pl_sd = plm_all[idx_tr].mean(), plm_all[idx_tr].std()
    plm_std = standardize(plm_all, pl_mu, pl_sd)
    if plm is None:
        art.notes.append(f"{ds} seed{seed}: PLM plausibility unavailable, term held at zero")

    # Mutation distance is identically 1 in a single-substitution library, so the
    # component has zero training variance and standardizes to zero by the rule
    # stated in Methods. Recorded rather than silently dropped.
    art.notes.append(f"{ds} seed{seed}: mutation-distance component has zero training variance")

    # ---- group construction per threshold, on the SAE representation ----
    grng = np.random.default_rng(10_000 + seed)
    w1, w2 = reps["sae"]["W"][:, 0], reps["sae"]["W"][:, 1]
    Zs = reps["sae"]["Z"]
    tau_bank = {}
    for tq in TAU_QUANTILE_GRID:
        tau = float(np.quantile(np.abs(np.concatenate([w1, w2])), tq))
        sp_i, sn_i, a_i, os_i = group_indices(w1, w2, tau)
        pool = np.arange(Zs.shape[1])
        rand_scores = [
            group_score(Zs, grng.choice(pool, size=len(sp_i), replace=False))
            for _ in range(N_RANDOM_DRAWS)
        ] if len(sp_i) else []
        shuffled = grng.permutation(pool)
        tau_bank[tq] = dict(
            tau=tau, sp=sp_i, sn=sn_i, a=a_i, os=os_i,
            R_sp=group_score(Zs, sp_i), R_sn=group_score(Zs, sn_i),
            R_a=group_score(Zs, a_i),
            R_sp_cw=group_score(Zs, sp_i, w1 + w2),
            R_rand=np.mean(rand_scores, axis=0) if rand_scores else np.zeros(n),
            R_shuf=group_score(Zs, shuffled[: len(sp_i)]),
            R_shuf_a=group_score(Zs, shuffled[len(sp_i) : len(sp_i) + len(a_i)]),
        )
        # Membership is recorded as global dictionary indices, not as positions in
        # this split's zero-variance-filtered subset. The filtered subset differs
        # between splits, so local indices are not comparable across them and any
        # overlap computed from them is meaningless.
        sae_live = np.flatnonzero(reps["sae"]["live"])
        art.groups.append(
            dict(dataset=ds, seed=seed, representation="sae", tau_quantile=tq, tau=tau,
                 n_shared_positive=len(sp_i), n_shared_negative=len(sn_i),
                 n_antagonistic=len(a_i), n_objective_specific=len(os_i),
                 n_features=Zs.shape[1],
                 sp_members=";".join(map(str, sae_live[sp_i])),
                 sn_members=";".join(map(str, sae_live[sn_i])),
                 antagonistic_members=";".join(map(str, sae_live[a_i])))
        )
        if len(sp_i) == 0:
            art.notes.append(f"{ds} seed{seed} tau_q={tq}: shared-positive group empty")

    # Dense-matched groups repeat the whole construction on a dense representation:
    # "dense" is the final layer, "dense_l60" is the layer the SAE encodes.
    dense_banks = {}
    for rep in ("dense", "dense_l60"):
        if rep not in reps:
            continue
        d1, d2 = reps[rep]["W"][:, 0], reps[rep]["W"][:, 1]
        Zd = reps[rep]["Z"]
        bank = {}
        for tq in TAU_QUANTILE_GRID:
            tau = float(np.quantile(np.abs(np.concatenate([d1, d2])), tq))
            sp_i, sn_i, a_i, _ = group_indices(d1, d2, tau)
            bank[tq] = dict(tau=tau, R_sp=group_score(Zd, sp_i), R_a=group_score(Zd, a_i),
                            n_sp=len(sp_i), n_a=len(a_i))
            # Membership is stored for the dense arms on the same terms as the sparse
            # one, as global coordinate indices. Recording only the counts forced a
            # later analysis to refit these groups in order to compare them.
            dense_live = np.flatnonzero(reps[rep]["live"])
            art.groups.append(
                dict(dataset=ds, seed=seed, representation=rep, tau_quantile=tq, tau=tau,
                     n_shared_positive=len(sp_i), n_shared_negative=len(sn_i),
                     n_antagonistic=len(a_i), n_features=Zd.shape[1],
                     sp_members=";".join(map(str, dense_live[sp_i])),
                     sn_members=";".join(map(str, dense_live[sn_i])),
                     antagonistic_members=";".join(map(str, dense_live[a_i])))
            )
        dense_banks[rep] = bank

    # ---- utility assembly ----
    def std_train(v):
        return standardize(v, v[idx_tr].mean(), v[idx_tr].std())

    pred_sae = np.vstack([reps["sae"]["P"][0], reps["sae"]["P"][1], reps["sae"]["P"][2]])
    order_back = np.concatenate([idx_tr, idx_va, idx_te])
    pred_full = np.empty((n, 2))
    pred_full[order_back] = pred_sae
    obj_dense_by_rep = {}
    for rep in ("dense", "dense_l60"):
        if rep not in reps:
            continue
        pd_full = np.empty((n, 2))
        pd_full[order_back] = np.vstack(
            [reps[rep]["P"][0], reps[rep]["P"][1], reps[rep]["P"][2]]
        )
        obj_dense_by_rep[rep] = std_train(pd_full[:, 0]) + std_train(pd_full[:, 1])
    obj_sae = std_train(pred_full[:, 0]) + std_train(pred_full[:, 1])

    DENSE_ARM_REP = {"dense_matched": "dense", "dense_l60_matched": "dense_l60",
                     "dense_objective_only": "dense",
                     "dense_l60_objective_only": "dense_l60"}
    DENSE_OBJ_ONLY = {"dense_objective_only", "dense_l60_objective_only"}

    def utility(method, tq, l_sp, l_a, l_plm):
        b = tau_bank[tq]
        if method == "objective_only":
            return obj_sae
        if method == "objective_plus_plm":
            return obj_sae - l_plm * plm_std
        if method in DENSE_OBJ_ONLY:
            # Representation swap alone: dense objective predictors, no group terms.
            return obj_dense_by_rep[DENSE_ARM_REP[method]]
        base = obj_sae
        if method in DENSE_ARM_REP:
            rep = DENSE_ARM_REP[method]
            d = dense_banks[rep][tq]
            return (obj_dense_by_rep[rep] + l_sp * std_train(d["R_sp"])
                    - l_a * std_train(d["R_a"]))
        if method == "random_sparse":
            return base + l_sp * std_train(b["R_rand"]) - l_a * std_train(b["R_a"])
        if method == "shuffled_group":
            return base + l_sp * std_train(b["R_shuf"]) - l_a * std_train(b["R_shuf_a"])
        if method == "shared_negative":
            return base + l_sp * std_train(b["R_sn"]) - l_a * std_train(b["R_a"])
        if method == "antagonistic_reward":
            return base + l_sp * std_train(b["R_a"]) - l_a * std_train(b["R_sp"])
        if method == "coefficient_weighted":
            return base + l_sp * std_train(b["R_sp_cw"]) - l_a * std_train(b["R_a"])
        if method == "sae_featureboost":
            return base + l_sp * std_train(b["R_sp"]) - l_a * std_train(b["R_a"])
        if method == "sae_featureboost_plus_plm":
            return base + l_sp * std_train(b["R_sp"]) - l_a * std_train(b["R_a"]) - l_plm * plm_std
        raise ValueError(method)

    uses_plm = {"objective_plus_plm", "sae_featureboost_plus_plm"}
    # Arms with no group term have nothing to tune over the threshold or the group
    # weights; giving them a grid would only add ties resolved by grid order.
    no_group = {"objective_only", "objective_plus_plm",
                "dense_objective_only", "dense_l60_objective_only"}
    uses_group = {m for m in METHODS if m not in no_group}

    # Validation Pareto set for weight selection; test outcomes are untouched here.
    joint_va = set(np.flatnonzero(joint_top_mask(Yva, JOINT_TOP_QUANTILE)).tolist())
    candidate_rows = {}
    primary_tau = TAU_QUANTILE_GRID[0]

    active_methods = [m for m in METHODS
                      if DENSE_ARM_REP.get(m, "sae") in reps]
    for method in active_methods:
        taus = TAU_QUANTILE_GRID if method in uses_group else [TAU_QUANTILE_GRID[0]]
        l_sps = LAMBDA_GROUP_GRID if method in uses_group else [0.0]
        l_as = LAMBDA_GROUP_GRID if method in uses_group else [0.0]
        l_pls = LAMBDA_PLM_GRID if method in uses_plm else [0.0]
        best = None
        for tq in taus:
            for l_sp in l_sps:
                for l_a in l_as:
                    for l_plm in l_pls:
                        u = utility(method, tq, l_sp, l_a, l_plm)
                        uva = u[idx_va]
                        ordv = rank_candidates(
                            uva,
                            [obj_sae[idx_va], tau_bank[tq]["R_sp"][idx_va],
                             -np.arange(len(idx_va))],
                        )
                        sel = ordv[:K_PRIMARY]
                        # Primary criterion, then hypervolume as a continuous
                        # tie-break so that a coarse count cannot leave the choice
                        # to grid order.
                        key = (
                            len(set(sel.tolist()) & joint_va) / K_PRIMARY,
                            hypervolume2d(Yva[sel], ref),
                        )
                        if best is None or key > best[0]:
                            best = (key, tq, l_sp, l_a, l_plm)
        _, tq, l_sp, l_a, l_plm = best
        u = utility(method, tq, l_sp, l_a, l_plm)
        ute = u[idx_te]
        # Tie chain from Methods: utility, predicted objective sum, shared-positive
        # score, mutation distance (constant here), then variant identifier.
        lex_id = np.argsort(np.argsort(np.array(data["keys"], dtype=object)[idx_te].astype(str)))
        order = rank_candidates(
            ute, [obj_sae[idx_te], tau_bank[tq]["R_sp"][idx_te], -lex_id]
        )
        ep = endpoints_for(order, Yte, pareto_idx, joint_idx, ref, K_GRID)
        art.endpoints.append(
            dict(dataset=ds, seed=seed, method=method, n_test=len(idx_te),
                 n_pareto=len(pareto_idx), n_joint_top=len(joint_idx), **ep)
        )
        art.selection.append(
            dict(dataset=ds, seed=seed, method=method, tau_quantile=tq,
                 tau=tau_bank[tq]["tau"], lambda_sp=l_sp, lambda_a=l_a,
                 lambda_plm=l_plm, val_joint_precision_at_K=best[0][0],
                 val_hypervolume_at_K=best[0][1],
                 alpha_obj1=reps["sae"]["alphas"][0], alpha_obj2=reps["sae"]["alphas"][1],
                 alpha_dense_obj1=reps["dense"]["alphas"][0],
                 alpha_dense_obj2=reps["dense"]["alphas"][1])
        )
        rank_of = np.empty(len(idx_te), dtype=int)
        rank_of[order] = np.arange(1, len(idx_te) + 1)
        candidate_rows[f"utility_{method}"] = ute
        candidate_rows[f"rank_{method}"] = rank_of
        if method == "sae_featureboost":
            primary_tau = tq

    cand = pd.DataFrame(
        dict(
            dataset=ds, seed=seed,
            mutant=np.array(data["keys"], dtype=object)[idx_te],
            y1_std=Yte[:, 0], y2_std=Yte[:, 1],
            y1_raw=Yraw[idx_te, 0], y2_raw=Yraw[idx_te, 1],
            is_pareto=np.isin(np.arange(len(idx_te)), pareto_idx),
            is_joint_top=np.isin(np.arange(len(idx_te)), joint_idx),
            pred1=pred_full[idx_te, 0], pred2=pred_full[idx_te, 1],
            obj_sum_std=obj_sae[idx_te],
            # Group scores are reported at the threshold the primary method selected.
            tau_quantile=primary_tau,
            R_shared_positive=tau_bank[primary_tau]["R_sp"][idx_te],
            R_shared_negative=tau_bank[primary_tau]["R_sn"][idx_te],
            R_antagonistic=tau_bank[primary_tau]["R_a"][idx_te],
            plm_nll=plm_all[idx_te], plm_nll_std=plm_std[idx_te],
            mutation_distance=1,
            **candidate_rows,
        )
    )
    cand.to_csv(out_dirs["candidates"] / f"{ds}__seed{seed}.csv", index=False)


# --------------------------------------------------------------------------
def load_dataset(ds, manifest_dir, stores_dir, plm_dir):
    man = pd.read_csv(manifest_dir / f"{ds}.csv")
    var = man[man["split"] != "wt"].reset_index(drop=True)
    keys = var["mutant"].astype(str).tolist()
    out = {"keys": keys, "n": len(keys), "Y": var[["obj_A", "obj_B"]].to_numpy(float)}
    for rep, tag, required in (("sae", "sae_pos", True), ("dense", "dense_pos", True),
                               ("dense_l60", "dense_l60_pos", False)):
        path = stores_dir / f"{ds}__{tag}.pt"
        if not path.exists():
            if required:
                raise FileNotFoundError(path)
            out[rep] = None
            continue
        store = torch.load(path, map_location="cpu", weights_only=False)
        if [str(k) for k in store["keys"]] != keys:
            raise RuntimeError(f"{ds}: {tag} store keys do not match the manifest order")
        E = store["embeddings"].numpy().astype(np.float64)
        out[rep] = sp.csr_matrix(E) if rep == "sae" else E
    plm_path = plm_dir / f"plm_plausibility__{ds}.csv"
    if plm_path.exists():
        pl = pd.read_csv(plm_path).set_index("mutant")["nll_mut"]
        out["plm"] = pl.reindex(keys).to_numpy(float)
        if np.isnan(out["plm"]).any():
            raise RuntimeError(f"{ds}: PLM table does not cover every variant")
    else:
        out["plm"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/part2/manifests")
    ap.add_argument("--stores-dir", type=Path, default=ROOT / "outputs/part2/stores")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--plm-dir", type=Path, default=HERE / "outputs",
                    help="directory holding plm_plausibility__{dataset}.csv")
    ap.add_argument("--scaling", choices=("z", "center", "floor0.25"), default="z",
                    help="scaling of the feature columns; anything but z needs its own --out-dir")
    args = ap.parse_args()
    global SCALING
    SCALING = args.scaling
    if SCALING != "z" and args.out_dir.resolve() == (HERE / "outputs").resolve():
        ap.error("--scaling other than z must not write into the reported outputs directory")

    dirs = {
        "root": args.out_dir,
        "splits": args.out_dir / "splits",
        "candidates": args.out_dir / "candidates",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    art = SplitArtifacts()
    for ds in args.datasets:
        data = load_dataset(ds, args.manifest_dir, args.stores_dir, args.plm_dir)
        # Densify once per dataset; the SAE matrix is 64-sparse per row on disk.
        data["sae"] = data["sae"].toarray()
        have = [r for r in REPRESENTATIONS if data.get(r) is not None]
        print(f"[{ds}] n={data['n']} representations={have} "
              f"plm={'yes' if data['plm'] is not None else 'no'}", flush=True)
        for seed in args.seeds:
            run_split(ds, seed, data, data["plm"], art, dirs)
            print(f"  [{ds}] seed {seed} done", flush=True)
        del data

    pd.DataFrame(art.endpoints).to_csv(dirs["root"] / "split_level_endpoints.csv", index=False)
    pd.DataFrame(art.selection).to_csv(dirs["root"] / "model_selection.csv", index=False)
    pd.DataFrame(art.groups).to_csv(dirs["root"] / "feature_groups.csv", index=False)
    pd.DataFrame(art.quality).to_csv(dirs["root"] / "prediction_quality.csv", index=False)
    (dirs["root"] / "run_notes.txt").write_text("\n".join(sorted(set(art.notes))) + "\n")

    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = "unavailable"
    cfg = dict(
        datasets=args.datasets, seeds=args.seeds,
        train_frac=TRAIN_FRAC, val_frac=VAL_FRAC,
        alpha_grid=ALPHA_GRID, tau_quantile_grid=TAU_QUANTILE_GRID,
        lambda_group_grid=LAMBDA_GROUP_GRID, lambda_plm_grid=LAMBDA_PLM_GRID,
        scaling=SCALING, k_primary=K_PRIMARY, k_grid=K_GRID, joint_top_quantile=JOINT_TOP_QUANTILE,
        n_random_draws=N_RANDOM_DRAWS,
        methods=METHODS, python=sys.version.split()[0], platform=platform.platform(),
        numpy=np.__version__, scipy=scipy.__version__,
        pandas=pd.__version__, torch=torch.__version__, git_commit=commit,
    )
    (dirs["root"] / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
