#!/usr/bin/env python3
"""Why the empirical Pareto set is too small to serve as the primary endpoint.

Regenerates every column of tab:targets from the released candidate records. Three of
those columns -- the decorrelated front size, the harmonic-number benchmark, and the
objective correlation -- were previously printed in the table with no released output
behind them, so nothing could check them.

For each library and split:
  n_test         test-partition size
  n_pareto       nondominated test variants, both objectives maximized
  n_decorrelated mean front size after permuting objective 2 within the test partition,
                 which removes the dependence between the assays and keeps both marginals
  h_n            harmonic number H_n, the expected front size for n independent
                 continuous points
  r_objectives   Pearson correlation of the two objectives over the whole library, from
                 the processed manifest; it is a property of the library, not the split

Output: outputs/target_sets.csv (one row per library, means over splits)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_single_pass_evaluation import pareto_mask

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
N_PERM = 200


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    rows = []
    for f in sorted((args.out_dir / "candidates").glob("*__seed*.csv")):
        c = pd.read_csv(f, usecols=["dataset", "seed", "y1_raw", "y2_raw", "is_pareto"])
        Y = c[["y1_raw", "y2_raw"]].to_numpy()
        n = len(Y)
        rng = np.random.default_rng(int(c.seed.iloc[0]))
        dec = []
        for _ in range(N_PERM):
            Yp = Y.copy()
            Yp[:, 1] = rng.permutation(Yp[:, 1])
            dec.append(int(pareto_mask(Yp).sum()))
        rows.append(dict(dataset=c.dataset.iloc[0], seed=int(c.seed.iloc[0]), n_test=n,
                         n_pareto=int(c.is_pareto.sum()),
                         n_pareto_recomputed=int(pareto_mask(Y).sum()),
                         n_decorrelated=float(np.mean(dec)),
                         h_n=float((1.0 / np.arange(1, n + 1)).sum())))

    per = pd.DataFrame(rows)
    # The released Pareto flags and a fresh computation must agree, or the flags in the
    # candidate records are not what the evaluation used.
    bad = per[per.n_pareto != per.n_pareto_recomputed]
    if len(bad):
        raise SystemExit(f"Pareto flags disagree with recomputation on {len(bad)} splits")
    out = per.groupby("dataset")[["n_test", "n_pareto", "n_decorrelated",
                                  "h_n"]].mean().reset_index()
    r = {}
    for ds in out.dataset:
        m = pd.read_csv(ROOT / f"outputs/part2/manifests/{ds}.csv")
        m = m[m["split"] != "wt"]
        r[ds] = float(np.corrcoef(m.obj_A, m.obj_B)[0, 1])
    out["r_objectives"] = out.dataset.map(r)
    out.to_csv(args.out_dir / "target_sets.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("\nwrote target_sets.csv")


if __name__ == "__main__":
    main()
