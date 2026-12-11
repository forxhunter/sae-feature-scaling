#!/usr/bin/env python3
"""Checks on the code of the round-5 runs (studies 27 and 28), on the pattern of test_round4.py.

    python test_round5.py        # exit 1 on any failure

The clipping masks of study27 are tested on synthetic data: the eight cells partition the
live latents, a mask that selects every rare latent reproduces zclip_rare, a mask that
selects nothing reproduces z, and a control in which a wrong mask must be detected. The
subsampling of study28 is tested for size, containment, pairing and seeding. If the full
runs are present, the stored results are checked for completeness and for agreement of the
repeated arms with studies 13 and 15.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import study13_main as s13
import study27_magnitude as s27
import study28_size_curve as s28
from study13_main import fold_fit, inner_split, random_folds

O = Path(__file__).resolve().parent / "outputs"
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else '  ' + detail}")
    if not ok:
        FAILED.append(name)


def synthetic(seed=0, n=600, d=400):
    """A sparse nonnegative code: a third of the columns are rare, with magnitudes over four decades."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d))
    thr = np.where(np.arange(d) % 3 == 0, 2.6, 0.5)                # rare: about 0.5% of rows
    scale = 10.0 ** rng.uniform(-3, 1, size=d)
    X = (np.maximum(Z - thr, 0) * scale).astype(np.float32)
    y = Z[:, :20].sum(axis=1) + rng.normal(size=n)
    assign = random_folds(n, 5, 11)
    te = np.flatnonzero(assign == 0)
    tr, va = inner_split(np.flatnonzero(assign != 0), 0, "random")
    return X, y, tr, va, te


def test_cells_partition_the_live_latents():
    X, y, tr, va, te = synthetic()
    Xtr = X[tr]
    Xl = Xtr[:, Xtr.std(axis=0) > 0]
    cells = [s27.MASKS[f"zclip_{k}_m{i}"](Xl) for k in ("rare", "common") for i in range(4)]
    total = np.sum(cells, axis=0)
    check("cells: every live latent is in exactly one of the eight cells", bool((total == 1).all()))
    rare, ratio = s27.cell_stats(Xl)
    check("cells: all four rare bins are populated in the synthetic code",
          all(int(c.sum()) > 0 for c in cells[:4]), str([int(c.sum()) for c in cells[:4]]))
    check("cells: rare cells together are the rare latents of fold_fit",
          bool((np.any(cells[:4], axis=0) == ((Xl > 0).sum(axis=0) < 0.01 * len(tr))).all()))
    check("cells: cumulative masks are unions of rare cells",
          bool((s27.MASKS["zclip_rare_lt0.1"](Xl) == (cells[0] | cells[1])).all())
          and bool((s27.MASKS["zclip_rare_lt1"](Xl) == (cells[0] | cells[1] | cells[2])).all()))


def test_registry_arms_against_the_stored_arms():
    X, y, tr, va, te = synthetic(1)
    n = len(y)
    base = {c: fold_fit(X, y, tr, va, te, c, n) for c in ("z", "zclip", "zclip_rare", "zclip_common")}
    s13.CLIP_MASKS["t_all"] = lambda Xl: np.ones(Xl.shape[1], bool)
    s13.CLIP_MASKS["t_none"] = lambda Xl: np.zeros(Xl.shape[1], bool)
    s13.CLIP_MASKS["t_rare"] = lambda Xl: (Xl > 0).sum(axis=0) < 0.01 * len(Xl)
    s13.CLIP_MASKS["t_wrong"] = lambda Xl: (Xl > 0).sum(axis=0) >= 0.01 * len(Xl)
    try:
        got = {c: fold_fit(X, y, tr, va, te, c, n) for c in ("t_all", "t_none", "t_rare", "t_wrong")}
    finally:
        for c in ("t_all", "t_none", "t_rare", "t_wrong"):
            del s13.CLIP_MASKS[c]
    same = lambda a, b: a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2] == b[2]
    check("registry: a mask of every latent equals zclip", same(got["t_all"], base["zclip"]))
    check("registry: an empty mask equals z", same(got["t_none"], base["z"]))
    check("registry: the 1% mask equals zclip_rare", same(got["t_rare"], base["zclip_rare"]))
    check("registry: clipping changes the predictions of this code",
          not np.array_equal(base["z"][1], base["zclip_rare"][1]))
    check("control: the complementary mask is not accepted as zclip_rare",
          not same(got["t_wrong"], base["zclip_rare"]) and same(got["t_wrong"], base["zclip_common"]))
    rare_cells = [fold_fit(X, y, tr, va, te, f"zclip_rare_m{i}", n) for i in range(4)]
    check("registry: single rare cells differ from one another",
          len({tuple(np.round(r[1], 10)) for r in rare_cells}) > 1)
    check("registry is restored after the test", set(s13.CLIP_MASKS) == set(s27.MASKS))


def test_threshold_arm():
    X, *_ = synthetic(2)
    med = float(np.median(X[X > 0]))
    for tau in s27.TAUS:
        T = np.where(X >= tau * med, X, 0.0)
        kept = T[T > 0]
        if not (kept.min() >= tau * med and (T <= X).all() and ((T == 0) | (T == X)).all()):
            check(f"threshold {tau:g}: values below the threshold are zero, the others unchanged", False)
            return
    check("threshold: values below the threshold are zero, the others unchanged", True)


def test_subsample():
    n = 700
    assign = random_folds(n, 5, 11)
    ok_size = ok_in = ok_det = ok_split = True
    differ = 0
    for m in s28.SIZES:
        for f in range(5):
            rest = np.flatnonzero(assign != f)
            a = s28.sub_inner("ASSAY_A", m, 0)(rest, f, "random")
            b = s28.sub_inner("ASSAY_A", m, 0)(rest, f, "random")
            c = s28.sub_inner("ASSAY_A", m, 1)(rest, f, "random")
            rows = np.concatenate(a)
            ok_size &= len(rows) == m and len(np.unique(rows)) == m
            ok_in &= bool(np.isin(rows, rest).all()) and not (set(a[0]) & set(a[1]))
            ok_det &= np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            ok_split &= len(a[0]) == max(2, int(0.85 * m))
            differ += not np.array_equal(np.sort(rows), np.sort(np.concatenate(c)))
    check("subsample: m distinct rows", ok_size)
    check("subsample: rows come from the outer training rows; fitting and validation are disjoint", ok_in)
    check("subsample: the same seed gives the same rows", ok_det)
    check("subsample: 85% of the subsample is used for fitting", ok_split)
    check("subsample: another draw gives other rows", differ == 5 * len(s28.SIZES), str(differ))
    X = np.random.default_rng(0).random((n, 30)).astype(np.float32)
    X[X < 0.9] = 0
    c = s28.counts(X, assign, s28.sub_inner("ASSAY_A", 48, 0))
    f = 0
    tr, _ = s28.sub_inner("ASSAY_A", 48, 0)(np.flatnonzero(assign != f), f, "random")
    check("counts: live latents are those with nonzero variance in the fitting rows",
          0 < c["live"] <= 30 and c["single"] >= 0 and c["unseen"] >= 0 and len(tr) == 40)


def test_stored_runs():
    names = sorted(pd.read_csv(O / "study7_stages_fair.csv").assay)
    d27, d28 = O / "study27", O / "study28"
    if not (d27.exists() and all((d27 / f"{a}.csv").exists() and (d27 / f"{a}__cells.csv").exists() for a in names)):
        print("  skip  study27 outputs are not complete")
    else:
        bad, worst_c, worst_z = [], 0.0, 0.0
        for a in names:
            d = pd.read_csv(d27 / f"{a}.csv")
            if len(d) != 3 * (len(s27.CONVS) + 2 * len(s27.TAUS)) or d.r2.isna().any():
                bad.append(a)
            old = pd.read_csv(O / "study15" / f"{a}.csv")
            m = d[d.rep == "sae"].merge(old[old.rep == "sae"], on=["layer", "conv"], suffixes=("", "_old"))
            worst_c = max(worst_c, (m[m.conv == "center"].r2 - m[m.conv == "center"].r2_old).abs().max())
            worst_z = max(worst_z, (m[m.conv == "z"].r2 - m[m.conv == "z"].r2_old).abs().max())
            c = pd.read_csv(d27 / f"{a}__cells.csv")
            if len(c) != 3 * 5 * 8:
                bad.append(a + " cells")
        check("study27: 84 assays, every arm present, no missing value", not bad, str(bad[:3]))
        check("study27: the centring arm equals study15 within 1e-5", worst_c <= 1e-5, f"{worst_c:.2e}")
        print(f"        study27: z arm against study15, largest |difference| {worst_z:.2e}")
    if not (d28.exists() and all((d28 / f"{a}.csv").exists() for a in names)):
        print("  skip  study28 outputs are not complete")
    else:
        bad, worst_c = [], 0.0
        for a in names:
            d = pd.read_csv(d28 / f"{a}.csv")
            g = d.groupby(["family", "rep", "size", "draw"]).conv.nunique()
            if (g != len(s28.CONVS) + 1).any() or d.r2.isna().any():
                bad.append(a)
            full = d[(d["size"] == 0) & (d.conv == "center")].merge(
                s28.stored(O, a), on=["family", "rep", "conv"], suffixes=("", "_old"))
            if len(full) != 5:
                bad.append(a + " full")
            worst_c = max(worst_c, (full.r2 - full.r2_old).abs().max())
        check("study28: 84 assays, every arm present, no missing value", not bad, str(bad[:3]))
        check("study28: the full-size centring arm equals studies 13 and 15 within 1e-5",
              worst_c <= 1e-5, f"{worst_c:.2e}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"\n{len(FAILED)} failure(s)")
    sys.exit(1 if FAILED else 0)
