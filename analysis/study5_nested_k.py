#!/usr/bin/env python3
"""The k sweep, with k selected honestly.

The plain sweep in `study4_k_sweep.py` reports, for each assay, the best held-out R^2 over
a grid of k. That number is optimistically biased: k is chosen by maximizing the same
held-out score that is then reported, so "the peak beats the dense control" is selection on
the evaluation data and cannot be quoted. This matters because the biased version says the
sparse representation *wins*, which would invert the paper's conclusion; a claim that large
has to come from a protocol that cannot manufacture it.

Here every fold has three disjoint parts. The model is fitted on train, both the ridge
penalty and k are chosen on validation, and the reported prediction comes from test, which
neither choice ever saw. The fixed-k curve is computed from the same fits, so the shape and
the honest estimate come from one pass and cannot disagree by construction.

Three quantities per assay:

    k{K}        held-out R^2 at fixed k, which is the curve
    nested      R^2 with k chosen per fold on validation, which is the honest estimate
    oracle      R^2 at the single best k for this assay, which is the biased number
                study4 reports, retained only to quantify the bias

The gap between `nested` and `oracle` is the selection bias, and reporting both is the
point. Prediction recorded before running: nested will fall well short of oracle, and the
dense control will remain ahead on most assays.

Output: outputs/study5_nested_k.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from run_single_pass_evaluation import ALPHA_GRID, RidgePath
from scaleup_analyze import load_sae_weights

HERE = Path(__file__).resolve().parent
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else np.nan


def topk_matrix(P, k):
    if k >= P.shape[1]:
        return P
    idx = np.argpartition(-P, k, axis=1)[:, :k]
    T = np.zeros_like(P)
    np.put_along_axis(T, idx, np.take_along_axis(P, idx, axis=1), axis=1)
    return T


def fold_fit(X, y, tr, va, te):
    """Fit on train, choose the penalty on validation, predict validation and test.

    Returns the validation R^2 used for selection and the test predictions, so the caller
    can pick k on the former without ever consulting the latter.
    """
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    live = sd > 0
    if live.sum() < 2:
        return -np.inf, np.zeros(len(te))
    Z = np.ascontiguousarray(((X[:, live] - mu[live]) / sd[live]).astype(np.float64))
    path = RidgePath(Z[tr])
    c = float(y[tr].mean())
    best = None
    for a in ALPHA_GRID:
        w = path.coef(y[tr] - c, a)
        s = r2(y[va], Z[va] @ w + c)
        if best is None or s > best[0]:
            best = (s, w)
    pred_te = Z[te] @ best[1] + c
    del Z, path
    gc.collect()
    return best[0], pred_te


def evaluate(X, y, assign, folds):
    """Per-fold validation scores and test predictions for one representation."""
    val = np.full(folds, -np.inf)
    pred = np.zeros(len(y))
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.85 * len(rest)))
        tr, va = rest[:cut], rest[cut:]
        val[f], pred[te] = fold_fit(X, y, tr, va, te)
    return val, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-assays", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    W_enc, b_dec = load_sae_weights()
    meta = pd.read_csv(args.out_dir / "scaleup_assays.csv")
    store = args.out_dir / "scaleup_stores"
    have = [a for a in meta.assay if (store / f"{a}.pt").exists()]
    meta = meta[meta.assay.isin(have)].sort_values("coverage")
    take = meta.iloc[np.linspace(0, len(meta) - 1, min(args.n_assays, len(meta)),
                                 dtype=int)]

    rows = []
    for assay in take.assay:
        d = torch.load(store / f"{assay}.pt", map_location="cpu", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        ok = np.isfinite(y) & np.isfinite(E).all(axis=1)
        E, y = E[ok], y[ok]
        if len(y) < 200 or y.std() == 0:
            del d, E
            gc.collect()
            continue

        n = len(y)
        assign = np.random.default_rng(11).permutation(n) % args.folds
        _, pred_dense = evaluate(E, y, assign, args.folds)
        dense = r2(y, pred_dense)

        mu, sd = E.mean(axis=1, keepdims=True), E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z, E
        gc.collect()

        val = np.zeros((len(KS), args.folds))
        preds = np.zeros((len(KS), n))
        for i, k in enumerate(KS):
            T = topk_matrix(P, k)
            val[i], preds[i] = evaluate(T, y, assign, args.folds)
            if T is not P:
                del T
            gc.collect()

        fixed = {f"k{k}": r2(y, preds[i]) for i, k in enumerate(KS)}
        # Honest: k chosen per fold on validation, which never sees the test partition.
        nested_pred = np.zeros(n)
        chosen = []
        for f in range(args.folds):
            i = int(np.argmax(val[:, f]))
            chosen.append(KS[i])
            te = np.flatnonzero(assign == f)
            nested_pred[te] = preds[i][te]
        nested = r2(y, nested_pred)
        # Biased: the single k that maximizes the reported held-out score.
        oracle_i = int(np.argmax([fixed[f"k{k}"] for k in KS]))
        oracle, oracle_k = fixed[f"k{KS[oracle_i]}"], KS[oracle_i]

        rows.append(dict(assay=assay, n=n, dense=dense, nested=nested,
                         oracle=oracle, oracle_k=oracle_k,
                         chosen_k_mode=int(stats.mode(chosen, keepdims=False).mode),
                         **fixed))
        print(f"  {assay[:32]:32s} dense={dense:+.3f} nested={nested:+.3f} "
              f"oracle={oracle:+.3f} (k={oracle_k})  bias={oracle - nested:+.3f}",
              flush=True)
        del d, P, preds
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "study5_nested_k.csv", index=False)
    if len(r) < 5:
        print("\ntoo few assays completed")
        return

    print("\n" + "=" * 72)
    print(f"Fixed-k curve, median held-out R^2 over {len(r)} assays\n")
    med = {k: r[f"k{k}"].median() for k in KS}
    lo, hi = min(med.values()), max(med.values())
    for k in KS:
        bar = "#" * max(0, int(52 * (med[k] - lo) / (hi - lo + 1e-9)))
        tag = "  <- median peak" if med[k] == hi else ("  <- trained k" if k == 64 else "")
        print(f"  k={k:<6d} {med[k]:+.3f}  {bar}{tag}")

    print("\n" + "=" * 72)
    print("Does choosing k honestly beat the dense control?\n")
    print(f"  median dense              {r.dense.median():+.3f}")
    print(f"  median nested (honest)    {r.nested.median():+.3f}")
    print(f"  median oracle (biased)    {r.oracle.median():+.3f}")
    print(f"\n  selection bias, oracle - nested: median "
          f"{(r.oracle - r.nested).median():+.3f}")
    for name in ("nested", "oracle"):
        w = int((r[name] > r.dense).sum())
        p = stats.binomtest(w, len(r), 0.5).pvalue
        dl = (r[name] - r.dense)
        print(f"  {name:7s} beats dense on {w}/{len(r)}  "
              f"median delta {dl.median():+.3f}  sign p={p:.3f}")
    print("\n  Only the nested row is quotable. The oracle row is what selecting k on the")
    print("  reported score would have claimed, and the difference is the bias it hides.")
    print("\nwrote study5_nested_k.csv")


if __name__ == "__main__":
    main()
