#!/usr/bin/env python3
"""Checks on the code of the round-3 runs (studies 19 to 24), on the pattern of test_primitives.py.

Each test targets a property whose failure would not show in a result table: a validation
block that shares sites with the fitting set, a Top-k code with the wrong number of
entries, a forward pass that differs from the reference implementation, a lasso record that
reports convergence wrongly, grid-end shares computed from the values that happened to be
selected, or a table that a missing run would leave half written.

    python test_round3.py        # exit 1 on any failure
"""
from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from round3_common import strict_position_inner
from study6_conditioning import topk_matrix
from study13_main import inner_split, position_folds

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else '  ' + detail}")
    if not ok:
        FAILED.append(name)


def test_strict_position_split():
    rng = np.random.default_rng(0)
    worst_share, ok_disjoint, ok_later, ok_nearest = 0.0, True, True, True
    for trial in range(20):
        n_sites = int(rng.integers(30, 200))
        pos = np.repeat(np.arange(n_sites), rng.integers(1, 20, size=n_sites))
        pos = pos[rng.permutation(len(pos))]                 # store order is not position order
        assign = position_folds(pos, 5)
        inner = strict_position_inner(pos)
        for f in range(5):
            rest = np.flatnonzero(assign != f)
            te = np.flatnonzero(assign == f)
            tr, va = inner(rest, f, "position_strict")
            ok_disjoint &= not (set(pos[tr]) & set(pos[va])) and not (set(pos[tr]) & set(pos[te]))
            ok_disjoint &= not (set(pos[va]) & set(pos[te]))
            ok_disjoint &= len(tr) + len(va) == len(rest) and not (set(tr) & set(va))
            ok_later &= pos[va].min() > pos[tr].max()
            # the cut is the site boundary nearest to 85% of the training rows
            p = np.sort(pos[rest])
            starts = np.flatnonzero(np.diff(p) != 0) + 1
            cut = max(2, int(0.85 * len(rest)))
            ok_nearest &= abs(len(tr) - cut) == int(np.abs(starts - cut).min())
            worst_share = max(worst_share, abs(len(va) / len(rest) - 0.15))
    check("site-disjoint split: fitting, validation and test share no site", ok_disjoint)
    check("site-disjoint split: validation sites are later than every fitting site", ok_later)
    check("site-disjoint split: cut at the site boundary nearest to 85%", ok_nearest)
    check("site-disjoint split: validation share within 0.10 of 15%", worst_share < 0.10,
          f"largest deviation {worst_share:.3f}")


def test_store_order_split_can_share_sites():
    """Negative control: the earlier validation block does share sites when rows are unordered."""
    rng = np.random.default_rng(1)
    pos = np.repeat(np.arange(60), 10)
    pos = pos[rng.permutation(len(pos))]
    assign = position_folds(pos, 5)
    rest = np.flatnonzero(assign != 0)
    tr, va = inner_split(rest, 0, "position")
    check("store-order validation block shares sites with fitting on unordered rows (control)",
          bool(set(pos[tr]) & set(pos[va])))


def test_topk_matrix():
    rng = np.random.default_rng(2)
    P = np.maximum(rng.normal(size=(50, 400)).astype(np.float32), 0)
    for k in (1, 8, 64, 128):
        T = topk_matrix(P, k)
        nz = (T > 0).sum(axis=1)
        kth = -np.sort(-P, axis=1)[:, k - 1]
        check(f"Top-k keeps at most k entries and exactly the k largest (k={k})",
              bool(np.all(nz <= k)) and bool(np.all((T > 0) <= (P >= kth[:, None])))
              and np.allclose(T[T > 0], P[T > 0]))


def test_interprot_forward():
    """encode() against a second, torch implementation of the forward pass stated in study24_interprot.py."""
    import study24_interprot as S
    rng = np.random.default_rng(3)
    H = rng.normal(size=(40, 1280)).astype(np.float32) * 3 + 0.5
    w = dict(w_enc=rng.normal(size=(1280, 4096)).astype(np.float32) / 30,
             w_dec=rng.normal(size=(4096, 1280)).astype(np.float32) / 30,
             b_enc=rng.normal(size=4096).astype(np.float32) / 10,
             b_pre=rng.normal(size=1280).astype(np.float32) / 10)
    P, mu, sd = S.encode(H, w)
    x = torch.from_numpy(H).double()
    m, s = x.mean(dim=-1, keepdim=True), x.std(dim=-1, keepdim=True)      # unbiased, as released
    pre = ((x - m) / (s + 1e-5)).float()
    pre = (pre - torch.from_numpy(w["b_pre"])) @ torch.from_numpy(w["w_enc"]) + torch.from_numpy(w["b_enc"])
    vals, idx = torch.topk(pre, S.K, dim=-1)
    ref = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals)).numpy()
    ours = topk_matrix(P, S.K)
    check("InterProt: pre-Top-k code equals ReLU of the reference pre-activations",
          np.allclose(P, np.maximum(pre.numpy(), 0), atol=1e-4))
    check("InterProt: Top-k of the rectified code equals rectified Top-k of the reference",
          np.allclose(ours, ref, atol=1e-4), f"max dev {np.abs(ours - ref).max():.2e}")
    check("InterProt: k is 128", S.K == 128)


def test_lasso_record():
    import study20_readouts as R
    rng = np.random.default_rng(4)
    n, p = 300, 40
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = X[:, :3] @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=n)
    tr, va, te = np.arange(0, 200), np.arange(200, 250), np.arange(250, 300)
    S = R.scale(X, tr, "z")
    pred, pick = R.fit_lasso(S, y, tr, va, te)
    i, conv, bad = (int(v) for v in pick.split("|"))
    check("lasso: a well-conditioned problem converges at every path point", conv == 1 and bad == 0, pick)
    check("lasso: prediction of the selected point is accurate", R.r2(y[te], pred) > 0.95)
    # Force the iteration limit: every multi-iteration path point must be reported unconverged.
    old = R.LASSO_ITER
    R.LASSO_ITER = 1
    try:
        Xc = (X @ rng.normal(size=(p, p))).astype(np.float32)            # correlated columns
        yc = Xc @ rng.normal(size=p) + 0.1 * rng.normal(size=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, pick1 = R.fit_lasso(R.scale(Xc, tr, "z"), yc, tr, va, te)
    finally:
        R.LASSO_ITER = old
    check("lasso: unconverged path points are reported when the iteration limit is 1 (control)",
          int(pick1.split("|")[2]) > 0, pick1)


def test_scale_conventions():
    import study20_readouts as R
    rng = np.random.default_rng(5)
    X = rng.normal(size=(100, 30)).astype(np.float32) * rng.uniform(0.01, 5, size=30).astype(np.float32)
    X[:, 0] = 0.0                                        # a dead column is removed
    tr = np.arange(70)
    Z = R.scale(X, tr, "z")
    check("scale: dead columns are dropped", Z.shape[1] == 29)
    check("scale z: unit variance on the fitting rows", np.allclose(Z[tr].std(axis=0), 1, atol=1e-3))
    C = R.scale(X, tr, "center")
    check("scale center: fitting mean zero, scale unchanged",
          np.allclose(C[tr].mean(axis=0), 0, atol=1e-4)
          and np.allclose(C[tr].std(axis=0), X[tr][:, 1:].std(axis=0), rtol=1e-3))
    F = R.scale(X, tr, "floor0.25")
    sd = X[tr][:, 1:].std(axis=0)
    low = sd < np.quantile(sd, 0.25)
    check("scale floor: columns below the floor keep a standard deviation below 1, others have 1",
          bool(np.all(F[tr][:, low].std(axis=0) < 1)) and np.allclose(F[tr][:, ~low].std(axis=0), 1, atol=1e-3))
    K = R.scale(X, tr, "zclip")
    check("scale zclip: held-out values lie inside the fitting range, fitting rows unchanged",
          bool(np.all(K[70:] <= Z[tr].max(axis=0) + 1e-6)) and bool(np.all(K[70:] >= Z[tr].min(axis=0) - 1e-6))
          and np.allclose(K[tr], Z[tr]))


def test_grid_end_shares():
    import summarize_study20 as S
    d = pd.DataFrame(dict(rep=["dense"], picks=["16|10.0|40;64|100.0|40;64|100.0|40;1024|10.0|40"]))
    S.lines.clear()
    S.edge_line(d, "t", *S.AXES["mlp_wide"])
    line = S.lines[-1]
    check("grid ends: shares refer to the ends of the grid, not of the selected values",
          "smallest width 0.25" in line and "largest width 0.25" in line
          and "smallest weight decay 0.00" in line and "largest weight decay 0.50" in line, line)
    try:
        S.edge_line(d, "t", *S.AXES["mlp_tuned"])
        check("grid ends: a value outside the declared grid is refused (control)", False)
    except AssertionError:
        check("grid ends: a value outside the declared grid is refused (control)", True)


def test_ranking_table_needs_all_runs():
    """table_ranking writes nothing unless the three conventions are present."""
    import make_tables_round3 as T
    with tempfile.TemporaryDirectory() as t:
        paper = Path(t)
        (paper / "SI/tables").mkdir(parents=True)
        old = T.O
        T.O = paper / "outputs"                          # no outputs_s9_* beside it
        try:
            T.table_ranking(paper)
        finally:
            T.O = old
        check("ranking table: not written when a convention is missing",
              not (paper / "SI/tables/ranking_scaling.tex").exists())


def test_holm():
    from analyze_inference_revision import holm
    p = [0.01, 0.04, 0.03, 0.005]
    adj = list(holm(p))
    ref = [0.03, 0.06, 0.06, 0.02]                       # step-down with monotonicity
    check("Holm: matches the hand calculation", np.allclose(adj, ref), str(adj))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"\n{len(FAILED)} failure(s)")
    sys.exit(1 if FAILED else 0)
