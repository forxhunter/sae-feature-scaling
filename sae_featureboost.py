#!/usr/bin/env python3
"""SAE-FeatureBoost: reference implementation of the published definitions.

This module is the released statement of what the manuscript means by a feature
group, a group score, the ranking utility, and the two evaluation protocols. The
numbers in the paper are produced by
``authoritative_analysis/run_single_pass_evaluation.py``, which imports its
metric primitives from here so that there is exactly one implementation of each.

Definitions follow the Methods sections:

* A **shared-positive** feature has a fitted coefficient above ``tau`` for both
  maximized objectives. Features negative for both objectives form a separate
  **shared-negative** group and are never pooled with shared-positive ones.
* An **antagonistic** feature exceeds ``tau`` in magnitude for both objectives
  with opposite signs.
* An **objective-specific** feature exceeds ``tau`` in magnitude for exactly one
  objective.
* A **group score** is the unweighted mean of the training-standardized
  activations of the group's members, so that neither a few large coefficients
  nor a few large-amplitude features dominate. An empty group scores zero and
  the event is reported through ``empty_groups``.
* Every utility component is standardized using statistics estimated on the
  training candidates. A component with zero training variance contributes zero
  and is listed in ``degenerate_components``.

The revision history matters for anyone comparing against an earlier draft. The
previous version of this file defined shared-beneficial features by matching
coefficient signs, which silently included features negative for both
objectives; defaulted to ten search rounds where the Methods specify five;
returned a constant 0.8 for protein language model plausibility; drew proposals
and broke ties without a seed; and returned ``np.random.randn()`` from all three
control experiments. Those behaviours are removed. There is no default
plausibility score: a scorer must be supplied, or the term must be disabled
explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------
# Multi-objective primitives. Checked in authoritative_analysis/test_primitives.py.
# ---------------------------------------------------------------------------
def pareto_mask(Y: np.ndarray) -> np.ndarray:
    """Boolean mask of nondominated rows of Y, both columns maximized.

    A point is dominated when another point is at least as good in both
    objectives and strictly better in at least one. Duplicated points are both
    nondominated, since neither strictly beats the other.
    """
    Y = np.asarray(Y, dtype=float)
    order = np.lexsort((-Y[:, 1], -Y[:, 0]))
    keep = np.zeros(len(Y), dtype=bool)
    best_y2 = -np.inf
    i = 0
    while i < len(order):
        j = i
        # Rows tied on objective 1 must be resolved as a block, otherwise a
        # strictly worse point could survive on ordering alone.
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
    """Dominated hypervolume of Y against a lower-left reference point."""
    Y = np.asarray(Y, dtype=float).reshape(-1, 2)
    if len(Y) == 0:
        return 0.0
    pts = Y[(Y[:, 0] > ref[0]) & (Y[:, 1] > ref[1])]
    if len(pts) == 0:
        return 0.0
    pts = pts[pareto_mask(pts)]
    pts = pts[np.argsort(-pts[:, 0])]
    hv, prev = 0.0, float(ref[1])
    for a, b in pts:
        if b > prev:
            hv += (a - ref[0]) * (b - prev)
            prev = b
    return float(hv)


def epsilon_additive(S: np.ndarray, P: np.ndarray) -> float:
    """Additive epsilon indicator from a selected set S to a target set P."""
    S = np.asarray(S, dtype=float).reshape(-1, 2)
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    if len(S) == 0 or len(P) == 0:
        return float("nan")
    shortfall = np.maximum(P[:, None, 0] - S[None, :, 0], P[:, None, 1] - S[None, :, 1])
    return float(shortfall.min(axis=1).max())


def joint_top_mask(Y: np.ndarray, quantile: float = 0.90) -> np.ndarray:
    """Variants at or above the given quantile of both objectives."""
    Y = np.asarray(Y, dtype=float)
    thr = np.quantile(Y, quantile, axis=0)
    return (Y[:, 0] >= thr[0]) & (Y[:, 1] >= thr[1])


def standardize(v: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """Standardize by training statistics; zero variance maps to a zero column."""
    v = np.asarray(v, dtype=float)
    return np.zeros_like(v) if sd <= 0 else (v - mu) / sd


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
class FeatureGroupCalculator:
    """Coefficient-defined feature groups and their unweighted group scores.

    Args:
        coef_obj1: fitted coefficients for objective 1, per training standard
            deviation of that objective.
        coef_obj2: fitted coefficients for objective 2, on the same scale.
        threshold: absolute coefficient threshold ``tau``. Use
            :meth:`from_quantile` to set it from a quantile of the coefficient
            magnitudes instead, which keeps the threshold comparable across
            datasets and splits.
    """

    def __init__(self, coef_obj1: np.ndarray, coef_obj2: np.ndarray, threshold: float):
        w1 = np.asarray(coef_obj1, dtype=float)
        w2 = np.asarray(coef_obj2, dtype=float)
        if w1.shape != w2.shape:
            raise ValueError(f"coefficient shapes differ: {w1.shape} vs {w2.shape}")
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        self.coef_obj1, self.coef_obj2, self.threshold = w1, w2, float(threshold)

        tau = self.threshold
        # Strictly positive for both objectives. Features negative for both are a
        # separate group, never folded in here.
        self.shared_positive_idx = np.flatnonzero((w1 > tau) & (w2 > tau))
        self.shared_negative_idx = np.flatnonzero((w1 < -tau) & (w2 < -tau))
        self.antagonistic_idx = np.flatnonzero(
            ((w1 > tau) & (w2 < -tau)) | ((w1 < -tau) & (w2 > tau))
        )
        big1, big2 = np.abs(w1) > tau, np.abs(w2) > tau
        self.objective_specific_idx = np.flatnonzero(big1 ^ big2)

    @classmethod
    def from_quantile(cls, coef_obj1, coef_obj2, quantile: float) -> "FeatureGroupCalculator":
        """Build with ``tau`` set to a quantile of the pooled coefficient magnitudes."""
        pooled = np.abs(np.concatenate([np.ravel(coef_obj1), np.ravel(coef_obj2)]))
        return cls(coef_obj1, coef_obj2, float(np.quantile(pooled, quantile)))

    @property
    def group_sizes(self) -> dict[str, int]:
        return {
            "shared_positive": len(self.shared_positive_idx),
            "shared_negative": len(self.shared_negative_idx),
            "antagonistic": len(self.antagonistic_idx),
            "objective_specific": len(self.objective_specific_idx),
        }

    @property
    def empty_groups(self) -> list[str]:
        return [name for name, size in self.group_sizes.items() if size == 0]

    def group_score(self, activations: np.ndarray, group: str) -> np.ndarray:
        """Unweighted mean activation over a group, for one or many candidates.

        ``activations`` must already be standardized on the training candidates.
        """
        A = np.atleast_2d(np.asarray(activations, dtype=float))
        idx = getattr(self, f"{group}_idx", None)
        if idx is None:
            raise ValueError(f"unknown group {group!r}")
        if len(idx) == 0:
            return np.zeros(A.shape[0])
        return A[:, idx].mean(axis=1)

    def compute_rewards(self, activations: np.ndarray) -> dict[str, np.ndarray]:
        """All four group scores at once."""
        return {g: self.group_score(activations, g) for g in self.group_sizes}


# ---------------------------------------------------------------------------
# Ranking utility
# ---------------------------------------------------------------------------
@dataclass
class UtilityWeights:
    """Weights of Equation (1). All are selected on validation data."""

    lambda_obj: float = 1.0
    lambda_shared_positive: float = 0.0
    lambda_antagonistic: float = 0.0
    lambda_mutation: float = 0.0
    lambda_plausibility: float = 0.0


@dataclass
class ComponentScaler:
    """Standardization of every utility component, estimated on training candidates."""

    stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    degenerate_components: list[str] = field(default_factory=list)

    def fit(self, name: str, values: np.ndarray) -> "ComponentScaler":
        v = np.asarray(values, dtype=float)
        mu, sd = float(v.mean()), float(v.std())
        self.stats[name] = (mu, sd)
        if sd <= 0 and name not in self.degenerate_components:
            # Mutation distance is identically one in a single-substitution
            # library, so this branch is expected there rather than exceptional.
            self.degenerate_components.append(name)
        return self

    def transform(self, name: str, values: np.ndarray) -> np.ndarray:
        if name not in self.stats:
            raise KeyError(f"component {name!r} was never fitted on training candidates")
        mu, sd = self.stats[name]
        return standardize(values, mu, sd)


def ranking_utility(
    pred_obj1: np.ndarray,
    pred_obj2: np.ndarray,
    shared_positive: np.ndarray,
    antagonistic: np.ndarray,
    mutation_distance: np.ndarray,
    plm_nll: np.ndarray,
    weights: UtilityWeights,
    scaler: ComponentScaler,
) -> np.ndarray:
    """Equation (1) on standardized components.

    Lower masked negative log-likelihood is better, so the plausibility term is
    subtracted, as are the mutation-distance and antagonistic penalties.
    """
    t = scaler.transform
    return (
        weights.lambda_obj * (t("pred_obj1", pred_obj1) + t("pred_obj2", pred_obj2))
        + weights.lambda_shared_positive * t("shared_positive", shared_positive)
        - weights.lambda_antagonistic * t("antagonistic", antagonistic)
        - weights.lambda_mutation * t("mutation_distance", mutation_distance)
        - weights.lambda_plausibility * t("plm_nll", plm_nll)
    )


def rank_candidates(
    utility: np.ndarray,
    predicted_objective_sum: np.ndarray,
    shared_positive: np.ndarray,
    mutation_distance: np.ndarray,
    identifiers: Sequence[str],
) -> np.ndarray:
    """Deterministic ranking, best first.

    The tie chain is the one stated in Methods: utility, then predicted objective
    sum, then shared-positive score, then smaller mutation distance, then the
    lexicographically smaller variant identifier. The result does not depend on
    input order, hash seeding, or set iteration.
    """
    ids = np.asarray([str(x) for x in identifiers])
    lex = np.argsort(np.argsort(ids))  # ascending rank of each identifier
    keys = [
        -lex,  # smaller identifier wins
        -np.asarray(mutation_distance, dtype=float),  # smaller distance wins
        np.asarray(shared_positive, dtype=float),
        np.asarray(predicted_objective_sum, dtype=float),
        np.asarray(utility, dtype=float),
    ]
    return np.lexsort(keys)[::-1]


# ---------------------------------------------------------------------------
# Evaluation protocols
# ---------------------------------------------------------------------------
def single_pass_rerank(utility: np.ndarray, identifiers: Sequence[str], **tie_terms) -> np.ndarray:
    """Score every held-out candidate once and order by decreasing utility."""
    n = len(utility)
    return rank_candidates(
        utility,
        tie_terms.get("predicted_objective_sum", np.zeros(n)),
        tie_terms.get("shared_positive", np.zeros(n)),
        tie_terms.get("mutation_distance", np.ones(n)),
        identifiers,
    )


@dataclass
class SearchConfig:
    """Configuration of the library-constrained iterative search.

    The defaults are the values stated in Methods. ``rounds`` is five, matching
    the manuscript; an earlier version of this file defaulted to ten.
    """

    beam_size: int = 50
    max_parent_distance: int = 5
    proposal_cap_per_member: int = 20
    rounds: int = 5
    seed: int = 0


class LibraryConstrainedSearch:
    """Beam search over measured library variants connected by one substitution.

    Traverses only variants that exist in the measured library, so every visited
    node has a recorded outcome. Nothing is generated. Every round appends to
    ``trace``: source, proposal, eligibility, utility, rank, and retention.
    """

    def __init__(
        self,
        library_ids: Sequence[str],
        neighbours: Callable[[str], Iterable[str]],
        utility_of: Callable[[Sequence[str]], np.ndarray],
        parent_distance: Callable[[str], int],
        config: SearchConfig | None = None,
    ):
        self.library_ids = list(library_ids)
        self.neighbours = neighbours
        self.utility_of = utility_of
        self.parent_distance = parent_distance
        self.config = config or SearchConfig()
        self.trace: list[dict] = []

    def run(self, start_id: str) -> list[str]:
        cfg = self.config
        beam = [start_id]
        visited = {start_id}
        for round_idx in range(cfg.rounds):
            proposals: list[tuple[str, str]] = []
            for source in beam:
                # Sorted so the proposal cap keeps the same candidates on every
                # run, rather than whatever a set happened to yield first.
                kept = 0
                for cand in sorted(self.neighbours(source)):
                    eligible = cand not in visited and (
                        self.parent_distance(cand) <= cfg.max_parent_distance
                    )
                    self.trace.append(
                        dict(round=round_idx, source=source, proposal=cand, eligible=eligible)
                    )
                    if eligible:
                        proposals.append((source, cand))
                        kept += 1
                        if kept >= cfg.proposal_cap_per_member:
                            break
            # Elitism: the current beam stays eligible for retention.
            pool = sorted({c for _, c in proposals} | set(beam))
            if not pool:
                break
            u = np.asarray(self.utility_of(pool), dtype=float)
            order = rank_candidates(
                u, u, np.zeros(len(pool)), [self.parent_distance(c) for c in pool], pool
            )
            beam = [pool[i] for i in order[: cfg.beam_size]]
            visited.update(beam)
            for rank, i in enumerate(order, start=1):
                self.trace.append(
                    dict(round=round_idx, proposal=pool[i], utility=float(u[i]),
                         rank=rank, retained=pool[i] in beam)
                )
        return beam


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
class ControlExperiment:
    """Matched controls. Each returns a real group score, never a random draw.

    All controls share the partitions, preprocessing, hyperparameter grids,
    validation rule, candidate library, and evaluation budget of the method under
    test, so any difference is attributable to the grouping rather than to
    unequal tuning.
    """

    @staticmethod
    def size_matched_random(activations: np.ndarray, group_size: int, seed: int,
                            n_draws: int = 5) -> np.ndarray:
        """Mean over independently drawn random feature subsets of matched size."""
        A = np.atleast_2d(np.asarray(activations, dtype=float))
        if group_size <= 0:
            return np.zeros(A.shape[0])
        rng = np.random.default_rng(seed)
        pool = np.arange(A.shape[1])
        draws = [A[:, rng.choice(pool, size=group_size, replace=False)].mean(axis=1)
                 for _ in range(n_draws)]
        return np.mean(draws, axis=0)

    @staticmethod
    def shuffled_membership(activations: np.ndarray, group_sizes: Sequence[int],
                            seed: int) -> list[np.ndarray]:
        """Reassign membership at random while preserving each group's size."""
        A = np.atleast_2d(np.asarray(activations, dtype=float))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(A.shape[1])
        out, cursor = [], 0
        for size in group_sizes:
            idx = perm[cursor : cursor + size]
            cursor += size
            out.append(A[:, idx].mean(axis=1) if size else np.zeros(A.shape[0]))
        return out

    @staticmethod
    def shared_negative(activations: np.ndarray, fg: FeatureGroupCalculator) -> np.ndarray:
        """Directionality control: reward features negative for both objectives."""
        return fg.group_score(activations, "shared_negative")

    @staticmethod
    def antagonistic(activations: np.ndarray, fg: FeatureGroupCalculator) -> np.ndarray:
        """Sign-flip control: reward the group the method penalizes."""
        return fg.group_score(activations, "antagonistic")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
def evaluate_selection(
    order: np.ndarray,
    measured_objectives: np.ndarray,
    reference_point: np.ndarray,
    budgets: Sequence[int] = (12, 24, 48, 96),
    joint_quantile: float = 0.90,
) -> dict:
    """Selection endpoints at each assay budget.

    Every rate is returned with its numerator and denominator, because a Pareto
    set of a handful of variants makes a bare percentage misleading.
    """
    Y = np.asarray(measured_objectives, dtype=float)
    pareto = set(np.flatnonzero(pareto_mask(Y)).tolist())
    joint = set(np.flatnonzero(joint_top_mask(Y, joint_quantile)).tolist())
    P = Y[sorted(pareto)]
    out = {"n_pareto": len(pareto), "n_joint_top": len(joint), "n_candidates": len(Y)}
    for K in budgets:
        sel = order[:K]
        jh = sum(1 for i in sel if i in joint)
        ph = sum(1 for i in sel if i in pareto)
        out[f"joint_recovered_at_{K}"] = jh
        out[f"joint_precision_at_{K}"] = jh / K
        out[f"joint_recall_at_{K}"] = jh / len(joint) if joint else float("nan")
        out[f"recovered_at_{K}"] = ph
        out[f"precision_at_{K}"] = ph / K
        out[f"recall_at_{K}"] = ph / len(pareto) if pareto else float("nan")
        out[f"hypervolume_at_{K}"] = hypervolume2d(Y[sel], reference_point)
        out[f"epsilon_at_{K}"] = epsilon_additive(Y[sel], P)
    return out


if __name__ == "__main__":
    print(__doc__)
