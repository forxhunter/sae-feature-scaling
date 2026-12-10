#!/usr/bin/env python3
"""A synthetic reproduction of the scaling artifact.

Dense inputs x ~ N(0, I_50), outcome y = x . beta + noise. A wide code of 2,000 rectified
random units: 500 frequently active units ReLU(W1 x) and 1,500 rarely active units
0.01 * ReLU(W2 x - 2.5), which fire on about 1% of inputs with small values, as the rare
latents of the SAE do. Top-k keeps the 20 largest entries per row, which come from the
frequent units. Ridge probes are fitted with the penalty chosen on a random validation split, under
per-feature z-scoring and under a variance floor at the 25th percentile.

Prints median held-out R^2 over 20 data sets and writes outputs/synthetic_demo.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import study13_main as m

HERE = Path(__file__).resolve().parent


def one(seed, n=400, d=50, width=2000, k=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    beta = rng.normal(size=d)
    y = X @ beta / np.sqrt(d) + 0.5 * rng.normal(size=n)
    W1 = rng.normal(size=(d, 500)).astype(np.float32) / np.sqrt(d)
    W2 = rng.normal(size=(d, width - 500)).astype(np.float32) / np.sqrt(d)
    U = np.hstack([np.maximum(X @ W1, 0.0),
                   0.01 * np.maximum(X @ W2 - 2.5, 0.0)]).astype(np.float32)
    from study6_conditioning import topk_matrix
    T = topk_matrix(U, k)
    assign = m.random_folds(n, 5, seed)
    out = {}
    for rep, M in (("dense", X), ("wide", U), ("wide_topk", T)):
        for r in m.run(M, y, assign, ("z", "floor0.25", "center", "zclip"), "random"):
            out[f"{rep}|{r['conv']}"] = r["r2"]
    act = (U > 0).sum(0)
    out["rare_units"] = int(((act > 0) & (act < 0.01 * n)).sum())
    return out


def main():
    rows = [one(s) for s in range(20)]
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "outputs/synthetic_demo.csv", index=False)
    med = d.median()
    print(med.round(3).to_string())
    for c in ("z", "floor0.25", "center", "zclip"):
        print(f"{c:10s} Top-k cost {med[f'wide|{c}'] - med[f'wide_topk|{c}']:+.3f}  "
              f"dense - wide {med[f'dense|{c}'] - med[f'wide|{c}']:+.3f}")


if __name__ == "__main__":
    main()
