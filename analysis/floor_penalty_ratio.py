#!/usr/bin/env python3
"""Penalty weight that the 25th-percentile floor leaves on the rarest latents.

By the ridge identity, dividing column j by d_j is a penalty weight d_j^2 on its raw
coefficient. Under the floor the smallest possible weight is sigma_25^2. This script reports,
per assay, sigma_25 and the median standard deviation of the live pre-Top-k latents
(computed on all variants), and the ratio (sigma_25 / median)^2.

Output: outputs/floor_penalty_ratio.csv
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
        sd = np.maximum((Z - b) @ W, 0).std(0)
        sd = sd[sd > 0]
        rows.append(dict(assay=a, sigma25=np.quantile(sd, 0.25), sigma_med=np.median(sd)))
    r = pd.DataFrame(rows)
    r["ratio"] = (r.sigma25 / r.sigma_med) ** 2
    r.to_csv(o / "floor_penalty_ratio.csv", index=False)
    print(r.ratio.median())


if __name__ == "__main__":
    main()
