"""Run A2 of outputs/audit_round7_plan.md: the neuropeptide classifiers at further numbers of latents.

Folds, ranking, classifier and scaling arms are those of audit6_np_probe.py; only the
numbers of latents are new. With `--tight` the standardized and centred fits of layer 18
at N = 800 and 2,000 are repeated with a tolerance of 1e-8 and at most 50,000 iterations.

Usage:  gpuq run --mem 0 --ncpu 5 -- python audit7_np_grid.py /path/to/neuropeptide_SAE_project --layer 18 [--tight]
Input:  outputs/audit6_np/maxpool_l18.npy or maxpool_l60.npy, and ids.csv
Output: outputs/audit7_np/grid_results_l18.csv, grid_results_l60.csv, grid_tight_l18.csv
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
from sklearn.metrics import roc_auc_score

from audit6_np_probe import ARMS, OUT as IN, SEED, assign_folds, f1_ranking, scale

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_np"
N_NEW = (100, 200, 450, 650, 800, 1500, 2000)
N_TIGHT = (800, 2000)


def one_fold(k, X, y, folds, published, layer, fmax, tight):
    tr, te = (folds != k) & (folds >= 0), folds == k
    order, _ = f1_ranking(X[tr], y[tr], fmax)
    pub = pd.read_csv(published / "test_results" / f"test_results_excluded_fold_{k}.csv")
    pub = dict(zip(pub["num_features"].astype(int), pub["test_accuracy"].astype(float)))
    nnz_all, n_tr = (X[tr] > 0).sum(0), int(tr.sum())
    rows = []
    for n in (N_TIGHT if tight else N_NEW):
        cols = order[:n]
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        base = dict(layer=layer, fold=k, n_features=n, n_train=n_tr, n_test=int(te.sum()),
                    published_test_accuracy=pub.get(n, np.nan),
                    selected_rare_lt1pct=int((nnz_all[cols] < 0.01 * n_tr).sum()),
                    share_test_above_fit_max=float((Xte > Xtr.max(0)).mean()))
        for arm in (("std", "center") if tight else ARMS):
            t0 = time.time()
            Ztr, Zte, info = scale(Xtr, Xte, arm)
            kw = dict(tol=1e-8, max_iter=50_000) if tight else dict(max_iter=3000)
            clf = LogisticRegression(solver="lbfgs", n_jobs=None, random_state=SEED, **kw).fit(Ztr, y[tr])
            acc = float((clf.predict(Zte) == y[te]).mean() * 100.0)
            rows.append(dict(base, arm=arm, test_accuracy=acc,
                             test_auroc=float(roc_auc_score(y[te], clf.decision_function(Zte))),
                             n_iter=int(clf.n_iter_[0]), seconds=round(time.time() - t0, 1), **info))
            print(f"layer {layer} fold {k} N={n:4d} {arm:8s} acc {acc:6.2f} (published {pub.get(n, float('nan')):6.2f}) "
                  f"iter {int(clf.n_iter_[0])} {time.time() - t0:.0f} s", flush=True)
    return rows


def main() -> None:
    args = sys.argv[1:]
    tight = "--tight" in args
    args = [a for a in args if a != "--tight"]
    layer = int(args[args.index("--layer") + 1])
    repo = Path(args[0])
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.ascontiguousarray(np.load(IN / f"maxpool_l{layer}.npy", mmap_mode="r"), dtype=np.float32)
    ids = pd.read_csv(IN / "ids.csv")
    y = ids["label"].to_numpy()
    folds = assign_folds(repo, ids)
    published = repo / "data" / "cross_validation" / f"layer_{layer}"
    fmax = X[folds >= 0].max(0) if layer == 60 else None
    n_jobs = min(10, int(os.environ.get("OMP_NUM_THREADS", "5")))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(one_fold)(k, X, y, folds, published, layer, fmax, tight) for k in range(10))
    df = pd.DataFrame([r for rows in res for r in rows])
    name = f"grid_tight_l{layer}.csv" if tight else f"grid_results_l{layer}.csv"
    df.to_csv(OUT / name, index=False)
    print("wrote", OUT / name, len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
