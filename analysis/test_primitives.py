#!/usr/bin/env python3
"""Checks for the multi-objective primitives used by the authoritative evaluation.

Every metric in the manuscript is computed from these four functions, so each is
checked against a case whose answer can be worked out by hand, including the tie
and duplicate cases that a naive Pareto implementation gets wrong.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sae_featureboost as reference  # the released reference module
from run_single_pass_evaluation import (
    RidgePath,
    epsilon_additive,
    hypervolume2d,
    joint_top_mask,
    pareto_mask,
    rank_candidates,
)


def brute_pareto(Y):
    n = len(Y)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (Y[j] >= Y[i]).all() and (Y[j] > Y[i]).any():
                keep[i] = False
                break
    return keep


def test_pareto_basic():
    Y = np.array([[3.0, 1.0], [1.0, 3.0], [2.0, 2.0], [0.0, 0.0], [2.5, 2.5]])
    got = pareto_mask(Y)
    assert (got == brute_pareto(Y)).all(), got
    assert got.tolist() == [True, True, False, False, True]


def test_pareto_ties_and_duplicates():
    # Equal objective-1 values, and an exact duplicate pair. Both duplicates are
    # nondominated because neither is strictly better than the other.
    Y = np.array([[2.0, 5.0], [2.0, 4.0], [2.0, 5.0], [1.0, 6.0], [3.0, 5.0]])
    assert (pareto_mask(Y) == brute_pareto(Y)).all()


def test_pareto_random_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        Y = rng.integers(0, 5, size=(rng.integers(2, 30), 2)).astype(float)
        assert (pareto_mask(Y) == brute_pareto(Y)).all(), Y


def test_hypervolume_hand_computed():
    # Reference (0,0); points (3,1) and (1,3) and dominated (1,1).
    # Sorted by y1 desc: (3,1) contributes 3*1=3; (1,3) contributes 1*(3-1)=2.
    Y = np.array([[3.0, 1.0], [1.0, 3.0], [1.0, 1.0]])
    assert abs(hypervolume2d(Y, np.array([0.0, 0.0])) - 5.0) < 1e-12
    # A single point is a rectangle.
    assert abs(hypervolume2d(np.array([[2.0, 4.0]]), np.array([1.0, 1.0])) - 3.0) < 1e-12
    # Points at or below the reference contribute nothing.
    assert hypervolume2d(np.array([[0.0, 5.0], [-1.0, 9.0]]), np.array([0.0, 0.0])) == 0.0
    assert hypervolume2d(np.empty((0, 2)), np.array([0.0, 0.0])) == 0.0


def test_hypervolume_monotone_under_adding_points():
    rng = np.random.default_rng(1)
    ref = np.array([-1.0, -1.0])
    Y = rng.normal(size=(40, 2))
    for k in range(1, 40):
        assert hypervolume2d(Y[:k], ref) <= hypervolume2d(Y[: k + 1], ref) + 1e-12


def test_epsilon_indicator():
    P = np.array([[3.0, 1.0], [1.0, 3.0]])
    # A set containing the whole target set needs no shift.
    assert abs(epsilon_additive(P, P)) < 1e-12
    # S is uniformly 1 below P in both objectives, so the shift is exactly 1.
    S = P - 1.0
    assert abs(epsilon_additive(S, P) - 1.0) < 1e-12
    # A set that dominates P has a negative indicator.
    assert epsilon_additive(P + 0.5, P) < 0


def test_rank_is_deterministic_and_uses_tie_chain():
    u = np.array([1.0, 1.0, 1.0, 2.0])
    second = np.array([5.0, 7.0, 7.0, 0.0])
    ident = -np.array([0, 2, 1, 3])  # negated so descending here means ascending id
    order = rank_candidates(u, [second, ident])
    # Highest utility first; then the two utility ties broken by `second`, and the
    # remaining tie between rows 1 and 2 broken toward the smaller identifier.
    assert order.tolist() == [3, 2, 1, 0]
    assert rank_candidates(u, [second, ident]).tolist() == order.tolist()


def test_ridge_matches_direct_solve_both_paths():
    rng = np.random.default_rng(3)
    for n, p in [(60, 20), (20, 60)]:
        X = rng.normal(size=(n, p))
        X -= X.mean(axis=0)
        y = rng.normal(size=n)
        y -= y.mean()
        path = RidgePath(X)
        for alpha in [1e-3, 1.0, 50.0]:
            got = path.coef(y, alpha)
            want = np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ y)
            assert np.allclose(got, want, atol=1e-6), (n, p, alpha, np.abs(got - want).max())


def test_canonical_endpoint_collapses_rescaled_duplicates():
    """Recovered, precision and recall at one budget are one statistic rescaled.

    Precision is the count over K and recall is the count over the target-set size,
    which is fixed within a split, so all three give identical paired tests.
    Reporting them separately inflates both the number of comparisons performed and
    the number of findings claimed.
    """
    from analyze_statistics import canonical_endpoint

    for k in (12, 24, 48, 96):
        fam = {canonical_endpoint(f"joint_{s}_at_{k}")
               for s in ("recovered", "precision", "recall")}
        assert len(fam) == 1, fam
        pareto = {canonical_endpoint(f"{s}_at_{k}")
                  for s in ("recovered", "precision", "recall")}
        assert len(pareto) == 1, pareto
        # The joint and strict-Pareto families are different targets and must not merge.
        assert fam != pareto
    # Continuous endpoints are left alone.
    for e in ("hypervolume_at_24", "epsilon_at_24"):
        assert canonical_endpoint(e) == e


def test_variant_identifier_yields_position():
    """The cluster bootstrap recovers position from the variant identifier."""
    import re

    pat = r"^[A-Za-z](\d+)[A-Za-z]$"
    assert re.match(pat, "N331C").group(1) == "331"
    assert re.match(pat, "A11C").group(1) == "11"
    assert re.match(pat, "T2S").group(1) == "2"
    # Must not silently match something that is not a single substitution.
    assert re.match(pat, "WT") is None
    assert re.match(pat, "A11C:D12E") is None


def test_analysis_and_reference_module_agree():
    """The analysis script and the released module must define the same metrics.

    They hold separate copies so that the script that produced the published
    numbers stays self-contained. This check fails the moment the two drift.
    """
    rng = np.random.default_rng(7)
    ref = np.array([-2.0, -2.0])
    for _ in range(100):
        Y = rng.normal(size=(rng.integers(5, 60), 2))
        assert (pareto_mask(Y) == reference.pareto_mask(Y)).all()
        assert (joint_top_mask(Y, 0.90) == reference.joint_top_mask(Y, 0.90)).all()
        assert abs(hypervolume2d(Y, ref) - reference.hypervolume2d(Y, ref)) < 1e-12
        P = Y[pareto_mask(Y)]
        S = Y[:5]
        a, b = epsilon_additive(S, P), reference.epsilon_additive(S, P)
        assert abs(a - b) < 1e-12


def test_reference_groups_separate_shared_positive_from_shared_negative():
    # The defect this replaces pooled the two by matching signs.
    w1 = np.array([0.5, -0.5, 0.5, -0.5, 0.3, 0.02])
    w2 = np.array([0.4, -0.4, -0.4, 0.4, 0.02, 0.01])
    fg = reference.FeatureGroupCalculator(w1, w2, threshold=0.1)
    assert fg.shared_positive_idx.tolist() == [0]
    assert fg.shared_negative_idx.tolist() == [1]
    assert sorted(fg.antagonistic_idx.tolist()) == [2, 3]
    assert fg.objective_specific_idx.tolist() == [4]
    assert set(fg.shared_positive_idx) & set(fg.shared_negative_idx) == set()


def test_reference_search_defaults_to_five_rounds():
    assert reference.SearchConfig().rounds == 5


def test_reference_refuses_an_unfitted_utility_component():
    # No constant fallback: an unscaled component is an error, not a default.
    try:
        reference.ranking_utility(
            *([np.zeros(3)] * 6),
            weights=reference.UtilityWeights(),
            scaler=reference.ComponentScaler(),
        )
    except KeyError:
        return
    raise AssertionError("expected a KeyError for an unfitted component")


def test_reference_flags_zero_variance_components():
    scaler = reference.ComponentScaler().fit("mutation_distance", np.ones(10))
    assert scaler.degenerate_components == ["mutation_distance"]
    assert (scaler.transform("mutation_distance", np.ones(3)) == 0).all()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} checks passed")
