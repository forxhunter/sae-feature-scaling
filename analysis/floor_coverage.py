#!/usr/bin/env python3
"""Do the variance floors bound the rare latents?

For the block-60 pre-Top-k code of every assay (all variants), the share of rare latents
(nonzero on fewer than 1% of variants) whose standard deviation lies below the floor
sigma_(q) for q in {0.10, 0.25, 0.50, 0.75}, and the share of all live latents below it.

Output: outputs/floor_coverage.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaleup_analyze import load_sae_weights

HERE = Path(__file__).resolve().parent


def main() -> None:
    W, b = load_sae_weights()
    o = HERE / "outputs"
    rows = []
    for a in pd.read_csv(o / "study7_stages_fair.csv").assay:
        E = torch.load(o / "scaleup_stores" / f"{a}.pt", weights_only=False)["dense"].float().numpy()
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        P = np.maximum((Z - b) @ W, 0.0)
        sd = P.std(0)
        live = sd > 0
        act = (P > 0).sum(0)
        rare = live & (act < 0.01 * len(P))
        r = dict(assay=a)
        for q in (0.10, 0.25, 0.50, 0.75):
            f = np.quantile(sd[live], q)
            r[f"rare_below_q{q:.2f}"] = float((sd[rare] < f).mean())
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(o / "floor_coverage.csv", index=False)
    print(d.median(numeric_only=True))
    print(d.min(numeric_only=True))


if __name__ == "__main__":
    main()
