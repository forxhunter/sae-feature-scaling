"""Post hoc diagnostic for the re-run of the neuropeptide classifiers.

See outputs/audit_round6_posthoc_note.md. Adds one arm to those of audit6_np_probe.py:
"gscale", in which the selected latents are centred and all divided by one number, the
median fitting standard deviation of the selected latents. It changes the strength of the
fixed L2 penalty as standardization does on the median latent and does not reweight
latents against each other. Training accuracy is recorded for every arm.

Usage:  gpuq run --mem 0 --ncpu 4 -- python audit6_np_posthoc.py /path/to/neuropeptide_SAE_project
Output: outputs/audit6_np/posthoc_results.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import LogisticRegression

from audit6_np_probe import OUT, SEED, assign_folds, f1_ranking, scale

N_LATENTS = {18: (320, 1000), 60: (540, 1000)}
ARMS = ("std", "center", "gscale")


def scale_posthoc(Xtr, Xte, arm):
    if arm != "gscale":
        Ztr, Zte, _ = scale(Xtr, Xte, arm)
        return Ztr, Zte
    mu, sd = Xtr.mean(0), Xtr.std(0)
    g = float(np.median(sd[sd > 0]))
    return (Xtr - mu) / g, (Xte - mu) / g


def one_fold(k, X, y, folds, layer, fmax):
    tr, te = (folds != k) & (folds >= 0), folds == k
    order, _ = f1_ranking(X[tr], y[tr], fmax)
    rows = []
    for n in N_LATENTS[layer]:
        cols = order[:n]
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        sd = Xtr.std(0)
        for arm in ARMS:
            Ztr, Zte = scale_posthoc(Xtr, Xte, arm)
            clf = LogisticRegression(max_iter=3000, solver="lbfgs", n_jobs=None, random_state=SEED).fit(Ztr, y[tr])
            rows.append(dict(layer=layer, fold=k, n_features=n, arm=arm,
                             train_accuracy=float((clf.predict(Ztr) == y[tr]).mean() * 100.0),
                             test_accuracy=float((clf.predict(Zte) == y[te]).mean() * 100.0),
                             coef_norm=float(np.linalg.norm(clf.coef_)), n_iter=int(clf.n_iter_[0]),
                             sd_median=float(np.median(sd)), sd_p10=float(np.quantile(sd, 0.1)),
                             sd_p90=float(np.quantile(sd, 0.9))))
            print(layer, k, n, arm, round(rows[-1]["train_accuracy"], 2), round(rows[-1]["test_accuracy"], 2), flush=True)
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
        del X
    pd.DataFrame(out).to_csv(OUT / "posthoc_results.csv", index=False)
    print("wrote", OUT / "posthoc_results.csv", len(out), "rows")


if __name__ == "__main__":
    main()
