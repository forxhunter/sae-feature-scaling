"""Run B3 of outputs/audit_round7_plan.md: the linear read-out of SAFFRON with the scaler varied.

The read-out of chitra-lab/SAFFRON (commit c11c6d1), `saffron/omp.py`, reconstructs a spatial
measure tau from the SAE latents of each spot: orthogonal matching pursuit with 1 to 20
latents and `RidgeCV` on all latents, five folds (`KFold(5, shuffle=True, random_state=0)`),
R2 of the pooled out-of-fold predictions. `_standardize` fits `StandardScaler` on all rows
before the folds are made. Data: the 256 latents committed with the colorectal tutorial
(`notebooks/data/colorectal_tumor.h5ad`), tumour and stroma region (domains 4 and 3), tau =
isodepth, as in `notebooks/global_spatial_variation_tutorial.ipynb`.

Arms (tau is standardized on all rows in every arm, as published):
  all_rows   scaler fitted on all rows before the folds (published)
  fold       scaler fitted on the fitting rows of each fold
  fold_clip  the same, held-out values clipped to the range of the fitting values
  center     mean of the fitting rows removed, no division
  none       no scaling

Usage:  gpuq run --mem 0 --ncpu 2 -- python audit7_saffron.py
Input:  outputs/audit7_saffron/colorectal_tumor.h5ad (copied from the repository, not released)
Output: outputs/audit7_saffron/results.csv, folds.csv, checks.txt
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import OrthogonalMatchingPursuit, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_saffron"
ARMS = ("all_rows", "fold", "fold_clip", "center", "none")
ALPHAS = np.logspace(-2, 6, 20)
MAX_K = 20
SEEDS = tuple(range(10))                 # 0 is the published seed
REGION = (4, 3)                          # tumour and stroma, as in the notebook


def load(path: Path = OUT / "colorectal_tumor.h5ad"):
    with h5py.File(path, "r") as f:
        H = f["obsm/sae_features"][:].astype(np.float64)
        tau = f["obs/isodepth"][:].astype(np.float64)
        dom = f["obs/domain"][:]
    keep = np.isin(dom, REGION)
    return H[keep], tau[keep]


def standardize_tau(tau):
    return (tau - tau.mean()) / (tau.std() + 1e-12)


def scale_fold(Htr, Hte, arm):
    """Returns fitting rows, held-out rows and a description of the held-out values."""
    info = dict(outside=0, max_abs_z=np.nan, zero_var=int((Htr.std(0) == 0).sum()),
                rare=int(((Htr > 0).sum(0) < 0.01 * Htr.shape[0]).sum()))
    if arm == "none":
        return Htr, Hte, info
    sc = StandardScaler(with_std=(arm != "center")).fit(Htr)
    Ztr, Zte = sc.transform(Htr), sc.transform(Hte)
    lo, hi = Ztr.min(0), Ztr.max(0)
    info["outside"] = int(((Zte < lo) | (Zte > hi)).sum())
    if arm == "fold_clip":
        Zte = np.clip(Zte, lo, hi)
    if arm != "center":
        info["max_abs_z"] = float(np.abs(Zte).max())
    return Ztr, Zte, info


def models():
    return [(f"omp_{k}", OrthogonalMatchingPursuit(n_nonzero_coefs=k)) for k in range(1, MAX_K + 1)] + \
           [("ridge", RidgeCV(alphas=ALPHAS))]


def cv_r2(H, ts, arm, seed):
    """Pooled out-of-fold R2 of every model, and one row of description per fold."""
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    Hall = StandardScaler().fit_transform(H) if arm == "all_rows" else None
    pred = {name: np.zeros(len(ts)) for name, _ in models()}
    folds = []
    for i, (tr, te) in enumerate(kf.split(H)):
        if arm == "all_rows":
            Ztr, Zte = Hall[tr], Hall[te]
            info = dict(outside=int(((Zte < Ztr.min(0)) | (Zte > Ztr.max(0))).sum()), max_abs_z=float(np.abs(Zte).max()),
                        zero_var=int((H[tr].std(0) == 0).sum()), rare=int(((H[tr] > 0).sum(0) < 0.01 * len(tr)).sum()))
        else:
            Ztr, Zte, info = scale_fold(H[tr], H[te], arm)
        folds.append(dict(arm=arm, seed=seed, fold=i, n_fit=len(tr), n_held_out=len(te), **info))
        for name, m in models():
            pred[name][te] = m.fit(Ztr, ts[tr]).predict(Zte)
    return {name: float(r2_score(ts, p)) for name, p in pred.items()}, folds


def published_curve(H, tau, seed=0):
    """`omp_r2_curve` of the repository, written out with scikit-learn calls as there."""
    Hs, ts = StandardScaler().fit_transform(H), standardize_tau(tau)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    return {name: float(r2_score(ts, cross_val_predict(m, Hs, ts, cv=kf))) for name, m in models()}


def in_sample_k2(H, tau):
    Hs, ts = StandardScaler().fit_transform(H), standardize_tau(tau)
    omp = OrthogonalMatchingPursuit(n_nonzero_coefs=2, fit_intercept=True).fit(Hs, ts)
    return sorted(int(i) for i in np.where(omp.coef_ != 0)[0]), float(r2_score(ts, omp.predict(Hs)))


def main() -> None:
    H, tau = load()
    ts = standardize_tau(tau)
    nnz = (H > 0).sum(0)
    sel, r2 = in_sample_k2(H, tau)
    ref = published_curve(H, tau)
    rows, folds = [], []
    for seed in SEEDS:
        for arm in ARMS:
            res, fo = cv_r2(H, ts, arm, seed)
            folds += fo
            rows += [dict(arm=arm, seed=seed, model=name, r2=v) for name, v in res.items()]
            print(f"seed {seed} {arm:9s} ridge {res['ridge']:.4f} omp_2 {res['omp_2']:.4f} omp_20 {res['omp_20']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    mine = df[(df.arm == "all_rows") & (df.seed == 0)].set_index("model")["r2"]
    gap = max(abs(mine[k] - v) for k, v in ref.items())
    lines = [f"spots {H.shape[0]}, latents {H.shape[1]}",
             f"latents nonzero in fewer than 1% of spots: {int((nnz < 0.01 * H.shape[0]).sum())}; in at most five spots: {int((nnz <= 5).sum())}; never: {int((nnz == 0).sum())}",
             f"mean number of nonzero latents per spot: {(H > 0).sum(1).mean():.1f}",
             f"in-sample OMP with two latents: latents {sel}, R2 {r2:.3f} (notebook: [45, 210], 0.808)",
             f"largest difference between the fold loop and cross_val_predict, published arm, seed 0: {gap:.2e}"]
    (OUT / "checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
