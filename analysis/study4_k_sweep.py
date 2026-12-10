#!/usr/bin/env python3
"""How does held-out accuracy vary with the number of coordinates kept?

The claim is about the top-$k$ operation, so vary $k$ directly rather than inferring the
curve from a single operating point. Pre-activations are computed once per assay and the
top-$k$ cut applied at each $k$, with $k=16{,}384$ recovering the unsparsified matrix.

The shape decides between two readings, and they mean different things:

    A peak near the trained k=64 would mean the sparsity level is matched to the
    representation, which is a statement about this autoencoder.

    Monotone improvement as k falls would mean the cut is acting as a variance control
    on an ill-conditioned design, which is a statement about the estimator and a weaker
    claim about the dictionary.

Study 3 already argued for the second reading, since a global magnitude threshold matched
top-$k$ exactly while random selection of the same sparsity failed. If that is right the
curve should be smooth and broad rather than peaked at 64, and its maximum need not sit at
the trained value. Recorded before running.

Evaluating a k=64-trained autoencoder at other k is off-distribution: this tests the
operation applied to a fixed pre-activation matrix, not a family of differently-trained
models, and no other checkpoint exists locally to test the latter.

Output: outputs/study4_k_sweep.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from study3_topk_specific import fit_r2, r2
from scaleup_analyze import load_sae_weights

HERE = Path(__file__).resolve().parent
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]


def topk_matrix(P, k):
    if k >= P.shape[1]:
        return P
    idx = np.argpartition(-P, k, axis=1)[:, :k]
    T = np.zeros_like(P)
    np.put_along_axis(T, idx, np.take_along_axis(P, idx, axis=1), axis=1)
    return T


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

        dense = fit_r2(E, y, args.folds, 11)
        mu, sd = E.mean(axis=1, keepdims=True), E.std(axis=1, keepdims=True)
        Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z, E
        gc.collect()

        got = {}
        for k in KS:
            T = topk_matrix(P, k)
            got[k] = fit_r2(T, y, args.folds, 11)
            if T is not P:
                del T
            gc.collect()
        best = max(KS, key=lambda k: (got[k] if np.isfinite(got[k]) else -np.inf))
        rows.append(dict(assay=assay, n=len(y), dense=dense, best_k=best,
                         **{f"k{k}": got[k] for k in KS}))
        print(f"  {assay[:34]:34s} dense={dense:+.3f}  best k={best:<5d} "
              f"k64={got[64]:+.3f}  peak={got[best]:+.3f}", flush=True)
        del d, P
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "study4_k_sweep.csv", index=False)
    if len(r) < 5:
        print("\ntoo few assays completed")
        return

    print("\n" + "=" * 70)
    print(f"Held-out R^2 against k, median over {len(r)} assays\n")
    med = {k: r[f"k{k}"].median() for k in KS}
    peak = max(KS, key=lambda k: med[k])
    for k in KS:
        bar = "#" * max(0, int(60 * (med[k] - min(med.values())) /
                              (max(med.values()) - min(med.values()) + 1e-9)))
        mark = "  <- median peak" if k == peak else ("  <- trained k" if k == 64 else "")
        print(f"  k={k:<6d} {med[k]:+.3f}  {bar}{mark}")

    print(f"\n  median curve peaks at k={peak}, trained value is 64")
    print(f"  per-assay best k: median {int(r.best_k.median())}, "
          f"range {int(r.best_k.min())} to {int(r.best_k.max())}")
    at64 = (r.best_k == 64).sum()
    print(f"  assays whose own optimum is exactly 64: {at64}/{len(r)}")
    print(f"  assays where k=16384 (no cut) is best: {(r.best_k == 16384).sum()}/{len(r)}")
    print("\nwrote study4_k_sweep.csv")


if __name__ == "__main__":
    main()
