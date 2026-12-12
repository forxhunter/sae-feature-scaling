"""Re-run of a published enzyme-function classifier on pooled SAE codes with the scaling varied.

Run A of outputs/audit_round6_stage3.md. The published `poc/benchmark_microbial.py`
(YueHuLab/esmc-sae-enzyme-function, commit 3438608) predicts the EC subclass (three levels)
of a protein from the mean-pooled layer-60 code of the ESMC-6B SAE: classes with at least
five proteins, one stratified 80/20 split with seed 42, `LogisticRegression(max_iter=500,
C=1.0)`. Its "binary" variant marks the 64 largest pooled values of a protein and is not
scaled; its "weights" variant standardizes all 16,384 columns with `StandardScaler`.

Arms here: binary (published), std (published), std_clip (standardized held-out values
clipped to the range of the fitting values of each latent), center, none.

With `--posthoc` (outputs/audit_round6_stage3_posthoc_note.md) two further arms are fitted
on the five splits of the padded pooling: std_clip_rare clips only the latents that are
nonzero in fewer than 1% of the training proteins, std_clip_common only the others.

With `--combined` (outputs/audit_round6_stage3_posthoc_note2.md) the third published input is
fitted: the binary block concatenated with the standardized magnitudes. comb_all fits the
scaler on all proteins before the split, as the published script does; comb_train fits it
on the training proteins; comb_train_clip also clips the held-out values. The same run
writes extreme_latents.csv, a description of the latents with standardized held-out values
above the largest value attainable in the training set.

Usage:  gpuq run --mem 0 --ncpu 4 -- python audit6_enz_probe.py [--pilot | --posthoc | --combined]
Output: outputs/audit6_enz/probe_results.csv (probe_results_posthoc.csv with --posthoc,
        probe_results_combined.csv and extreme_latents.csv with --combined)
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

OUT = Path(__file__).resolve().parent / "outputs" / "audit6_enz"
TOP_K = 64
ARMS = ("binary", "std", "std_clip", "center", "none")
RUNS = [("padded", 42), ("padded", 0), ("padded", 1), ("padded", 2), ("padded", 3), ("residues", 42)]


def binarize(W: np.ndarray) -> np.ndarray:
    B = np.zeros_like(W, dtype=np.uint8)
    for i in range(W.shape[0]):
        B[i, np.argpartition(-W[i], TOP_K)[:TOP_K]] = 1          # as in extract_microbial_sae.py
    return B


def labels(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ec3 = meta["ec"].map(lambda ec: ".".join(ec.split(".")[:3]))
    keep = ec3.map(ec3.value_counts()).to_numpy() >= 5
    return np.where(keep)[0], LabelEncoder().fit_transform(ec3[keep])


def scale(Xtr, Xte, arm):
    info = dict(n_outside=0, max_abs_z_test=np.nan)
    if arm in ("std_clip_rare", "std_clip_common"):
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        lo, hi = Ztr.min(0), Ztr.max(0)
        rare = (Xtr > 0).sum(0) < 0.01 * Xtr.shape[0]
        out = (Zte < lo) | (Zte > hi)
        big = np.abs(Zte) > np.sqrt(Xtr.shape[0])
        info = dict(n_outside=int(out.sum()), n_outside_rare=int(out[:, rare].sum()),
                    n_above_sqrt_n=int(big.sum()), n_above_sqrt_n_rare=int(big[:, rare].sum()),
                    latents_above_sqrt_n=int(big.any(0).sum()), latents_above_sqrt_n_rare=int(big.any(0)[rare].sum()),
                    max_abs_z_rare=float(np.abs(Zte[:, rare]).max()), max_abs_z_common=float(np.abs(Zte[:, ~rare]).max()))
        cols = rare if arm == "std_clip_rare" else ~rare
        Zte[:, cols] = np.clip(Zte[:, cols], lo[cols], hi[cols])
        info["max_abs_z_test"] = float(np.abs(Zte).max())
        return Ztr, Zte, info
    if arm in ("binary", "none"):
        return Xtr, Xte, info
    sc = StandardScaler(with_std=(arm != "center")).fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    lo, hi = Ztr.min(0), Ztr.max(0)
    info["n_outside"] = int(((Zte < lo) | (Zte > hi)).sum())
    if arm == "std_clip":
        Zte = np.clip(Zte, lo, hi)
    if arm != "center":
        info["max_abs_z_test"] = float(np.abs(Zte).max())
    return Ztr, Zte, info


def combined(W, B, tr, te, arm):
    """Binary block next to the standardized magnitudes; see the module docstring."""
    info = dict(n_outside=0, max_abs_z_test=np.nan)
    if arm == "comb_all":
        Z = StandardScaler().fit_transform(W)
        Ztr, Zte = Z[tr], Z[te]
    else:
        Ztr, Zte, info = scale(W[tr], W[te], "std_clip" if arm == "comb_train_clip" else "std")
    info["n_outside"] = int(((Zte < Ztr.min(0)) | (Zte > Ztr.max(0))).sum())
    info["max_abs_z_test"] = float(np.abs(Zte).max())
    f = np.float32
    return np.hstack([B[tr].astype(f), Ztr.astype(f)]), np.hstack([B[te].astype(f), Zte.astype(f)]), info


def extreme_latents(Xtr, Xte, pooling, seed):
    """Frequency of the latents whose standardized held-out value exceeds sqrt(n_train)."""
    n = Xtr.shape[0]
    share = (Xtr > 0).sum(0) / n
    sc = StandardScaler().fit(Xtr)
    big = np.abs(sc.transform(Xte)) > np.sqrt(n)
    rare, has = share < 0.01, big.any(0)
    sel = has & ~rare
    ratio = (Xte / np.maximum(Xtr.max(0), 1e-30))[:, ~rare][big[:, ~rare]]
    q = np.percentile(ratio, [25, 50, 75])
    return dict(pooling=pooling, seed=seed, n_train=n, latents_rare=int(rare.sum()), latents_common=int((~rare).sum()),
                extreme_rare=int((has & rare).sum()), extreme_common=int(sel.sum()),
                extreme_common_median_share=float(np.median(share[sel])),
                extreme_common_below5pct=float((share[sel] < 0.05).mean()),
                extreme_common_below10pct=float((share[sel] < 0.10).mean()),
                common_below5pct=float((share[~rare] < 0.05).mean()),
                common_below10pct=float((share[~rare] < 0.10).mean()),
                ratio_q25=float(q[0]), ratio_median=float(q[1]), ratio_q75=float(q[2]),
                extreme_values_common=int(big[:, ~rare].sum()))


def one_run(W, B, y, pooling, seed, arms=ARMS):
    n_classes = int(y.max()) + 1
    tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(np.zeros(len(y)), y))
    nnz = (W[tr] > 0).sum(0)
    base = dict(pooling=pooling, seed=seed, n=len(y), n_classes=n_classes, n_train=len(tr), n_test=len(te),
                rare_lt1pct=int((nnz < 0.01 * len(tr)).sum()), nonzero_le10=int((nnz <= 10).sum()),
                never_nonzero=int((nnz == 0).sum()), nonzero_once=int((nnz == 1).sum()),
                test_above_fit_max=int((W[te] > W[tr].max(0)).sum()))
    rows = []
    for arm in arms:
        t0 = time.time()
        X = B if arm == "binary" else W
        Ztr, Zte, info = combined(W, B, tr, te, arm) if arm.startswith("comb_") else scale(X[tr], X[te], arm)
        clf = LogisticRegression(max_iter=500, n_jobs=-1, C=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(Ztr, y[tr])
        proba = clf.predict_proba(Zte)
        rows.append(dict(base, arm=arm, top1=float((proba.argmax(1) == y[te]).mean()),
                         top5=float(top_k_accuracy_score(y[te], proba, k=5, labels=np.arange(n_classes))),
                         auroc=float(roc_auc_score(y[te], proba, multi_class="ovr", average="macro",
                                                   labels=np.arange(n_classes))),
                         train_top1=float((clf.predict(Ztr) == y[tr]).mean()),
                         n_iter=int(np.max(clf.n_iter_)), seconds=round(time.time() - t0, 1), **info))
        r = rows[-1]
        print(f"{pooling} seed {seed} {arm:8s} top1 {r['top1']:.4f} top5 {r['top5']:.4f} auroc {r['auroc']:.4f} "
              f"iter {r['n_iter']} {r['seconds']} s", flush=True)
    return rows


def main() -> None:
    pilot, posthoc, comb = "--pilot" in sys.argv, "--posthoc" in sys.argv, "--combined" in sys.argv
    meta = pd.read_csv(OUT / "meta.csv")
    keep, y = labels(meta)
    print(f"proteins {len(meta)}, in classes with at least five {len(keep)}, classes {int(y.max()) + 1}", flush=True)
    out, cache, ext = [], {}, []
    for pooling, seed in (RUNS[:1] if pilot else RUNS[:5] if posthoc or comb else RUNS):
        if pooling not in cache:
            W = np.load(OUT / f"weights_{pooling}.npy")
            cache = {pooling: (W[keep], binarize(W)[keep])}
        W, B = cache[pooling]
        if comb:
            tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(np.zeros(len(y)), y))
            ext.append(extreme_latents(W[tr], W[te], pooling, seed))
            pd.DataFrame(ext).to_csv(OUT / "extreme_latents.csv", index=False)
        out += one_run(W, B, y, pooling, seed, arms=("binary", "std") if pilot else
                       ("std_clip_rare", "std_clip_common") if posthoc else
                       ("comb_all", "comb_train", "comb_train_clip") if comb else ARMS)
    name = ("probe_results_pilot.csv" if pilot else "probe_results_posthoc.csv" if posthoc else
            "probe_results_combined.csv" if comb else "probe_results.csv")
    pd.DataFrame(out).to_csv(OUT / name, index=False)
    print("wrote", OUT / name, len(out), "rows")


if __name__ == "__main__":
    main()
