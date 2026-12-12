"""Re-run of a published classifier on max-pooled InterPLM codes, with the scaling varied.

Part of outputs/audit_round6_rerun_plan.md. The pipeline is the nested cross-validation of
akulikova64/neuropeptide_SAE_project (commit d6c9bc8), `src/python/train_log_reg_l18.py`
and `get_feature_ranking_l18_folds.py`: the 10,240 max-pooled latents are ranked by the F1
of a one-latent threshold classifier on the nine fitting folds, and a logistic regression
is fitted on the top N after `StandardScaler`. Folds, thresholds, solver, number of
iterations and seed are those of that code. Only the scaling changes between the arms:

  std        StandardScaler, as published
  std_clip   the same, with held-out standardized values clipped to the fitting range
  center     mean removed, no division
  none       no scaling

With `--layer 60` the same is done for the ESMC-6B layer-60 code, as in
`src/python/biohub_layer_60/` of that repository: the thresholds are fractions of each
latent's maximum over all training sequences, and the F1 is computed as in
`rank_features_l60.py`.

Usage:  gpuq run --mem 0 --ncpu 5 -- python audit6_np_probe.py /path/to/neuropeptide_SAE_project [--layer 60]
Input:  outputs/audit6_np/maxpool_l18.npy or maxpool_l60.npy, and ids.csv
Output: outputs/audit6_np/probe_results.csv or probe_results_l60.csv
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
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "audit6_np"
THRESHOLDS = np.array([0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.8], dtype=np.float32)
SEED = 9687254                     # default of train_log_reg_l18.py
N_FIXED = {18: (50, 320, 1000), 60: (50, 320, 540, 1000)}   # 320 and 540: the published models
ARMS = ("std", "std_clip", "center", "none")


def seqid_to_ac_key(seq_id: str) -> str:
    """As in the published code: positives are keyed by the token before ':'."""
    if "|" in seq_id:
        return seq_id
    return seq_id.split(":", 1)[0] if ":" in seq_id else seq_id


def assign_folds(repo: Path, ids: pd.DataFrame) -> np.ndarray:
    d = repo / "data" / "final_training_data"
    dfp = pd.read_csv(d / "combined_datasets_graphpart_mmseqs.csv")
    cl = pd.to_numeric(dfp["cluster"], errors="coerce").round().astype("Int64")
    pos = {str(a): int(c) for a, c in zip(dfp["AC"].astype(str), cl) if pd.notna(c)}
    dfn = pd.read_csv(d / "negative_dataset_10_folds.csv")
    fo = pd.to_numeric(dfn["fold"], errors="coerce").astype("Int64")
    neg = {str(e): int(f) for e, f in zip(dfn["entry"].astype(str), fo) if pd.notna(f)}
    out = np.full(len(ids), -1, dtype=np.int64)
    for i, (sid, lab) in enumerate(zip(ids["id"].astype(str), ids["label"])):
        f = pos.get(seqid_to_ac_key(sid)) if lab == 1 else neg.get(sid)
        if f is not None and 0 <= f <= 9:
            out[i] = f
    return out


def f1_ranking(X: np.ndarray, y: np.ndarray, fmax: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Latents ordered by the best F1 over the thresholds (ties by latent index).

    Without `fmax` the thresholds are absolute and the arithmetic is that of the layer-18
    script. With `fmax` (the maximum of each latent over all training sequences) they are
    fractions of it and the arithmetic is that of `rank_features_l60.py`."""
    best = np.zeros(X.shape[1])
    n_pos = int((y == 1).sum())
    Xp, Xn = X[y == 1], X[y == 0]
    for thr in THRESHOLDS:
        cut = thr if fmax is None else thr * fmax
        tp = (Xp > cut).sum(0).astype(np.float64)
        fp = (Xn > cut).sum(0).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            if fmax is None:
                fn = n_pos - tp
                prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
                rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
                f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
            else:
                prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
                rec = tp / n_pos
                f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
        best = np.maximum(best, f1)
    return np.argsort(-best, kind="stable"), best


def scale(Xtr: np.ndarray, Xte: np.ndarray, arm: str) -> tuple[np.ndarray, np.ndarray, dict]:
    info = dict(n_clipped=0, max_abs_z_test=np.nan)
    if arm == "none":
        return Xtr, Xte, info
    sc = StandardScaler(with_mean=True, with_std=(arm != "center")).fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    if arm == "std":
        info["max_abs_z_test"] = float(np.abs(Zte).max())
    if arm == "std_clip":
        lo, hi = Ztr.min(0), Ztr.max(0)
        info["n_clipped"] = int(((Zte < lo) | (Zte > hi)).sum())
        Zte = np.clip(Zte, lo, hi)
        info["max_abs_z_test"] = float(np.abs(Zte).max())
    return Ztr, Zte, info


def one_fold(k: int, X: np.ndarray, y: np.ndarray, folds: np.ndarray, published: Path, layer: int,
             fmax: np.ndarray | None) -> list[dict]:
    tr, te = (folds != k) & (folds >= 0), folds == k
    order, f1 = f1_ranking(X[tr], y[tr], fmax)
    val = pd.read_csv(published / "val_results" / f"val_results_excluded_fold_{k}.csv")
    pub = pd.read_csv(published / "test_results" / f"test_results_excluded_fold_{k}.csv")
    pub = dict(zip(pub["num_features"].astype(int), pub["test_accuracy"].astype(float)))
    n_best = int(val.loc[val["validation"].astype(float).idxmax(), "num_features"])
    nnz_all = (X[tr] > 0).sum(0)
    n_tr = int(tr.sum())
    rows = []
    for n in sorted(set(N_FIXED[layer]) | {n_best}):
        cols = order[:n]
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        nnz = nnz_all[cols]
        base = dict(layer=layer, fold=k, n_features=n, n_best_val_published=n_best, n_train=n_tr, n_test=int(te.sum()),
                    published_test_accuracy=pub.get(n, np.nan), f1_of_last_selected=float(f1[cols[-1]]),
                    selected_rare_lt1pct=int((nnz < 0.01 * n_tr).sum()), selected_nonzero_le10=int((nnz <= 10).sum()),
                    selected_min_nonzero=int(nnz.min()),
                    all_rare_lt1pct=int((nnz_all < 0.01 * n_tr).sum()), all_nonzero_le10=int((nnz_all <= 10).sum()),
                    all_never_nonzero=int((nnz_all == 0).sum()),
                    share_test_above_fit_max=float((Xte > Xtr.max(0)).mean()))
        for arm in ARMS:
            t0 = time.time()
            Ztr, Zte, info = scale(Xtr, Xte, arm)
            clf = LogisticRegression(max_iter=3000, solver="lbfgs", n_jobs=None, random_state=SEED)
            clf.fit(Ztr, y[tr])
            acc = float((clf.predict(Zte) == y[te]).mean() * 100.0)
            auc = float(roc_auc_score(y[te], clf.decision_function(Zte)))
            rows.append(dict(base, arm=arm, test_accuracy=acc, test_auroc=auc, n_iter=int(clf.n_iter_[0]),
                             seconds=round(time.time() - t0, 1), **info))
            print(f"fold {k} N={n:4d} {arm:8s} acc {acc:6.2f} (published {pub.get(n, float('nan')):6.2f}) "
                  f"auroc {auc:.4f} iter {int(clf.n_iter_[0])} {time.time() - t0:.0f} s", flush=True)
    return rows


def main() -> None:
    args = sys.argv[1:]
    layer = 18
    if "--layer" in args:
        layer = int(args[args.index("--layer") + 1])
        del args[args.index("--layer"):args.index("--layer") + 2]
    repo = Path(args[0])
    only = [int(a) for a in args[1:]] or list(range(10))
    X = np.load(OUT / f"maxpool_l{layer}.npy", mmap_mode="r")
    ids = pd.read_csv(OUT / "ids.csv")
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = ids["label"].to_numpy()
    folds = assign_folds(repo, ids)
    print("sequences per fold:", np.bincount(folds[folds >= 0], minlength=10).tolist(),
          "without fold:", int((folds < 0).sum()), flush=True)
    published = repo / "data" / "cross_validation" / f"layer_{layer}"
    fmax = X[folds >= 0].max(0) if layer == 60 else None
    n_jobs = min(len(only), int(os.environ.get("OMP_NUM_THREADS", "5")))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(one_fold)(k, X, y, folds, published, layer, fmax) for k in only)
    df = pd.DataFrame([r for rows in res for r in rows])
    name = ("probe_results" + ("" if layer == 18 else f"_l{layer}") + ("" if len(only) == 10 else "_pilot") + ".csv")
    df.to_csv(OUT / name, index=False)
    print("wrote", OUT / name, len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
