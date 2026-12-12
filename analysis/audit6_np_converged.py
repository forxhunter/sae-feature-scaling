"""Stages 1 and 2 of the re-run with a tight solver tolerance (outputs/audit_round6_stage3.md, run B).

The published code fits `LogisticRegression(max_iter=3000, solver="lbfgs")` with the
default tolerance of 1e-4. With centred or unscaled latents of small spread the solver
stops after a few dozen iterations. This script repeats the fits with `tol = 1e-8` and at
most 50,000 iterations for the arms of audit6_np_probe.py and the common divisor of
audit6_np_posthoc.py.

Usage:  gpuq run --mem 0 --ncpu 4 -- python audit6_np_converged.py /path/to/neuropeptide_SAE_project
Output: outputs/audit6_np/converged_results.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import LogisticRegression

from audit6_np_posthoc import N_LATENTS, scale_posthoc
from audit6_np_probe import OUT, SEED, assign_folds, f1_ranking, scale

ARMS = ("std", "std_clip", "center", "none", "gscale")
TOL, MAX_ITER = 1e-8, 50_000


def one_fold(k, X, y, folds, layer, fmax):
    tr, te = (folds != k) & (folds >= 0), folds == k
    order, _ = f1_ranking(X[tr], y[tr], fmax)
    rows = []
    for n in N_LATENTS[layer]:
        cols = order[:n]
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        for arm in ARMS:
            t0 = time.time()
            if arm == "gscale":
                Ztr, Zte = scale_posthoc(Xtr, Xte, arm)
            else:
                Ztr, Zte, _ = scale(Xtr, Xte, arm)
            clf = LogisticRegression(max_iter=MAX_ITER, tol=TOL, solver="lbfgs", random_state=SEED).fit(Ztr, y[tr])
            rows.append(dict(layer=layer, fold=k, n_features=n, arm=arm,
                             train_accuracy=float((clf.predict(Ztr) == y[tr]).mean() * 100.0),
                             test_accuracy=float((clf.predict(Zte) == y[te]).mean() * 100.0),
                             coef_norm=float(np.linalg.norm(clf.coef_)), n_iter=int(clf.n_iter_[0]),
                             seconds=round(time.time() - t0, 1)))
            print(layer, k, n, arm, round(rows[-1]["test_accuracy"], 2), rows[-1]["n_iter"], rows[-1]["seconds"], flush=True)
    return rows


def main() -> None:
    repo = Path(sys.argv[1])
    ids = pd.read_csv(OUT / "ids.csv")
    y = ids["label"].to_numpy()
    folds = assign_folds(repo, ids)
    out = []
    for layer in (18, 60):
        X = np.ascontiguousarray(np.load(OUT / f"maxpool_l{layer}.npy", mmap_mode="r"), dtype=np.float32)
        fmax = X[folds >= 0].max(0) if layer == 60 else None
        with parallel_config(backend="loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=int(os.environ.get("OMP_NUM_THREADS", "4")))(
                delayed(one_fold)(k, X, y, folds, layer, fmax) for k in range(10))
        out += [r for rows in res for r in rows]
        pd.DataFrame(out).to_csv(OUT / "converged_results.csv", index=False)
        del X
    print("wrote", OUT / "converged_results.csv", len(out), "rows")


if __name__ == "__main__":
    main()
