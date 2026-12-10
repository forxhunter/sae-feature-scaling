#!/usr/bin/env python3
"""How positional is the inner validation split of the original protocol?

The validation set is the last 15% of each outer training split in store order. Stores keep
ProteinGym's row order, which follows position, so this measures, per assay and fold, the
fraction of validation variants whose site also appears among the fitting rows, and the
rank correlation between row order and position.

Output: outputs/validation_overlap.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent


def main() -> None:
    o = HERE / "outputs"
    rows = []
    for a in pd.read_csv(o / "study7_stages_fair.csv").assay:
        p = np.asarray(torch.load(o / "scaleup_stores" / f"{a}.pt", weights_only=False)["positions"])
        n = len(p)
        assign = np.random.default_rng(11).permutation(n) % 5
        shared = []
        for f in range(5):
            rest = np.flatnonzero(assign != f)
            cut = max(2, int(0.85 * len(rest)))
            shared.append(np.isin(p[rest[cut:]], p[rest[:cut]]).mean())
        rows.append(dict(assay=a, rho_order_position=stats.spearmanr(np.arange(n), p).statistic,
                         val_site_shared=float(np.mean(shared))))
    r = pd.DataFrame(rows)
    r.to_csv(o / "validation_overlap.csv", index=False)
    print(r.median(numeric_only=True), (r.val_site_shared < 0.2).sum())


if __name__ == "__main__":
    main()
