#!/usr/bin/env python3
"""Unit tests for the primitives behind the scaling analyses.

Run: PYTHONPATH=code/analysis python code/verification/test_scaling_primitives.py
"""
from __future__ import annotations

import numpy as np

from run_single_pass_evaluation import RidgePath
from study6_conditioning import r2, topk_matrix
from study10_scaling_matrix import fold_fit, position_folds, random_folds, scale


def test_ridge_path_matches_closed_form():
    rng = np.random.default_rng(0)
    for n, p in ((40, 10), (20, 60)):          # primal and dual branches
        X = rng.normal(size=(n, p))
        X -= X.mean(0)
        y = rng.normal(size=n)
        path = RidgePath(X)
        for a in (0.1, 10.0):
            w = path.coef(y, a)
            ref = np.linalg.solve(X.T @ X + a * np.eye(p), X.T @ y)
            assert np.allclose(w, ref, atol=1e-8), (n, p, a)


def test_r2():
    y = np.array([1.0, 2.0, 3.0])
    assert r2(y, y) == 1.0
    assert abs(r2(y, np.full(3, 2.0))) < 1e-12


def test_topk_keeps_k_largest():
    P = np.array([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 4.0, 1.0]])
    T = topk_matrix(P, 2)
    assert np.array_equal(T, np.array([[3.0, 0.0, 2.0, 0.0], [0.0, 5.0, 4.0, 0.0]]))


def test_floor_bounds_divisor():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 8)) * np.array([1e-6, 1e-3, 0.1, 1, 1, 2, 3, 4])
    d = scale(X, "floor0.25")
    assert d.min() >= np.quantile(X.std(0), 0.25) - 1e-15
    assert np.allclose(scale(X, "z"), X.std(0))
    assert np.all(scale(X, "center") == 1.0)


def test_clipping_leaves_fit_and_bounds_test_values():
    rng = np.random.default_rng(2)
    n = 120
    X = rng.normal(size=(n, 5))
    y = X[:, 0] + 0.1 * rng.normal(size=n)
    tr, va, te = np.arange(80), np.arange(80, 100), np.arange(100, 120)
    v1, p1 = fold_fit(X, y, tr, va, te, "z", n)
    v2, p2 = fold_fit(X, y, tr, va, te, "zclip", n)
    assert np.isfinite(p1).all() and np.isfinite(p2).all()
    X2 = X.copy()
    X2[te, 1] = 1e6                              # an extreme test value
    _, p3 = fold_fit(X2, y, tr, va, te, "zclip", n)
    assert np.abs(p3).max() < 100


def test_position_folds_are_contiguous_and_disjoint():
    pos = np.repeat(np.arange(30), 4)
    f = position_folds(pos, 5)
    assert set(f) == {0, 1, 2, 3, 4}
    for k in range(5):
        sites = np.unique(pos[f == k])
        assert sites.max() - sites.min() + 1 == len(sites)
    for s in np.unique(pos):
        assert len(set(f[pos == s])) == 1


def test_random_folds_balanced():
    f = random_folds(103, 5)
    assert np.bincount(f).max() - np.bincount(f).min() <= 1


def test_study13_inner_split_and_rare_clipping():
    import study13_main as m
    rest = np.arange(100)
    tr, va = m.inner_split(rest, 0, "random")
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 100
    tr2, va2 = m.inner_split(rest, 0, "position")
    assert va2.min() > tr2.max()                  # a block of later rows
    rng = np.random.default_rng(3)
    n = 200
    X = rng.normal(size=(n, 6)).astype(np.float32) + 5
    X[:, 0] = 0.0
    X[:3, 0] = 1e-4                               # a rare column, active on 3 rows
    X[150, 0] = 1.0                               # far outside its range at test time
    y = X[:, 1] + 0.1 * rng.normal(size=n)
    tr, va, te = np.arange(100), np.arange(100, 140), np.arange(140, 200)
    _, p_z, _, _ = m.fold_fit(X, y, tr, va, te, "z", n)
    _, p_r, _, _ = m.fold_fit(X, y, tr, va, te, "zclip_rare", n)
    i = 150 - 140
    assert abs(p_r[i] - y[150]) <= abs(p_z[i] - y[150])     # clipping the rare column helps


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_strict_position_inner_is_site_disjoint_and_complete():
    from round3_common import strict_position_inner
    from study13_main import position_folds
    rng = np.random.default_rng(3)
    pos = np.repeat(np.arange(60), rng.integers(1, 20, size=60))
    pos = pos[rng.permutation(len(pos))]                       # store order is arbitrary
    assign = position_folds(pos, 5)
    inner = strict_position_inner(pos)
    for f in range(5):
        rest = np.flatnonzero(assign != f)
        tr, va = inner(rest, f, "position_strict")
        assert len(np.intersect1d(tr, va)) == 0
        assert np.array_equal(np.sort(np.concatenate([tr, va])), rest)
        assert len(np.intersect1d(pos[tr], pos[va])) == 0
        assert pos[va].min() > pos[tr].max()
        assert 0.05 < len(va) / len(rest) < 0.30
        te = np.flatnonzero(assign == f)
        assert len(np.intersect1d(pos[te], pos[rest])) == 0


def test_run_default_inner_split_unchanged():
    from study13_main import NESTED_POOL, inner_split, random_folds, run
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 30)).astype(np.float32)
    y = X[:, 0] + 0.1 * rng.normal(size=120)
    a = random_folds(120, 5, 11)
    r0 = run(X, y, a, NESTED_POOL, "random")
    r1 = run(X, y, a, NESTED_POOL, "random", inner=inner_split)
    assert [x["r2"] for x in r0] == [x["r2"] for x in r1]

