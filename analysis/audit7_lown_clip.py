#!/usr/bin/env python3
"""Low-N fitness probes: the published standardization with every column clipped.

`study18_lownsae.py` re-ran the learning-curve protocol of Tsui, Talreja and Aghazadeh
(2025) and has an arm that clips the standardized held-out values of rare columns only.
The re-runs of the other audited pipelines clip every column. This script adds that arm.
It reads the representations stored by `study18_lownsae.py` and repeats its splits with
the same random streams. The note `outputs/audit_round7_lown_note.md` was written before
the first run and gives the prediction.

Arms
  standard   StandardScaler fitted on the training rows, as published
  clip_all   the same, with the standardized validation and test values clipped to the
             range of the standardized training rows, in every column

Check: the `standard` arm must reproduce the test Spearman stored by the earlier run.

Run:  python audit7_lown_clip.py            writes outputs/audit7_lown/results.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
SRC = HERE / "outputs/lownsae"
OUT = HERE / "outputs/audit7_lown"
DATASETS = ["DLG4_HUMAN_Faure_2021", "F7YBW8_MESOW_Ding_2023", "GFP_AEQVI_Sarkisyan_2016",
            "GRB2_HUMAN_Faure_2021", "SPG1_STRSG_Olson_2014", "SPG1_STRSG_Wu_2016"]
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
TRAIN_SIZES = [6, 8, 24, 96, 384]
ARMS = ("standard", "clip_all")
TOL = 1e-9


class Scaled:
    """StandardScaler fitted on the training rows; `clip_all` bounds every other row."""

    def __init__(self, mode: str, X: np.ndarray):
        if mode not in ARMS:
            raise ValueError(mode)
        self.mode = mode
        self.mu = X.mean(0)
        sd = X.std(0)
        self.d = np.where(sd > 0, sd, 1.0)      # StandardScaler leaves constant columns at 1
        Z = (X - self.mu) / self.d
        self.lo, self.hi = Z.min(0), Z.max(0)

    def raw(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.d

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = self.raw(X)
        if self.mode == "clip_all":
            Z = np.clip(Z, self.lo, self.hi)
        return Z

    def share_outside(self, X: np.ndarray) -> float:
        Z = self.raw(X)
        return float(((Z < self.lo) | (Z > self.hi)).mean())


def fit_one(mode, X_tr, y_tr, X_val, y_val):
    """Penalty chosen on the validation rows, as in the earlier run (first best kept)."""
    sc = Scaled(mode, X_tr)
    Z_tr, Z_val = sc(X_tr), sc(X_val)
    best = None
    for a in ALPHAS:
        s = r2_score(y_val, Ridge(alpha=a).fit(Z_tr, y_tr).predict(Z_val))
        if best is None or s > best[0]:
            best = (s, a)
    if best[0] != best[0]:                      # nan with one validation row
        best = (best[0], ALPHAS[0])
    return Ridge(alpha=best[1]).fit(Z_tr, y_tr), sc, best[1]


def splits(n: int):
    """The splits of study18_lownsae.probes, with its random streams."""
    for seed in range(3):
        rng = np.random.RandomState(seed)
        hold = rng.choice(n, int(n * 0.1), replace=False)
        pool = np.setdiff1d(np.arange(n), hold)
        for rerun in range(3):
            rr = np.random.RandomState(seed + rerun * 1000)
            for size in TRAIN_SIZES:
                tr = rr.choice(pool, size, replace=False)
                vs = max(1, int(0.1 * len(tr)))
                rr.shuffle(tr)
                yield seed, rerun, size, tr[vs:], tr[:vs], hold


def run(ds: str) -> pd.DataFrame:
    y = np.load(SRC / f"{ds}_y.npy")
    feats = {k: np.load(SRC / f"{ds}_{k}.npy", mmap_mode="r") for k in ("ft", "sae")}
    rows = []
    for seed, rerun, size, tr, va, hold in splits(len(y)):
        for key, F in feats.items():
            Xtr, Xva, Xte = (np.asarray(F[i], dtype=np.float64) for i in (tr, va, hold))
            for mode in ARMS:
                m, sc, alpha = fit_one(mode, Xtr, y[tr], Xva, y[va])
                p = m.predict(sc(Xte))
                rows.append(dict(dataset=ds, seed=seed, rerun=rerun, train_size=size, model=key,
                                 conv=mode, alpha=alpha, n_train=len(tr),
                                 columns_not_constant=int((Xtr.std(0) > 0).sum()),
                                 share_test_outside=sc.share_outside(Xte),
                                 test_spearman=spearmanr(y[hold], p).statistic,
                                 test_r2=r2_score(y[hold], p)))
    return pd.DataFrame(rows)


def check_against_stored(ds: str, new: pd.DataFrame) -> float:
    """Largest absolute difference of the standard arm from the earlier run."""
    old = pd.read_csv(SRC / f"{ds}_results.csv")
    old = old[old.conv == "standard"]
    key = ["dataset", "seed", "rerun", "train_size", "model"]
    m = new[new.conv == "standard"].merge(old, on=key, suffixes=("", "_stored"), validate="1:1")
    if len(m) != len(old) or len(m) != 3 * 3 * len(TRAIN_SIZES) * 2:
        raise SystemExit(f"{ds}: {len(m)} runs matched, {len(old)} stored")
    d = (m.test_spearman - m.test_spearman_stored).abs()
    return float(np.nanmax(d.to_numpy())) if d.notna().any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for ds in args.datasets:
        df = run(ds)
        worst = check_against_stored(ds, df)
        print(f"{ds}: standard arm against the stored run, largest absolute difference {worst:.2e}",
              flush=True)
        if not worst < TOL:
            raise SystemExit(f"{ds}: the standard arm does not reproduce the stored run")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if set(args.datasets) == set(DATASETS):
        out.to_csv(OUT / "results.csv", index=False)
        print(f"wrote {OUT / 'results.csv'} ({len(out)} rows)")
    else:
        print("subset of the data sets: nothing written")


if __name__ == "__main__":
    main()
