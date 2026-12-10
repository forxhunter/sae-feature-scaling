#!/usr/bin/env python3
"""Column diagnostics of the fixed-seed random projection used in study10.

study7 seeded its random projection with Python's salted hash(), so its draw cannot be
reproduced. study10 seeds it with crc32 of the assay name; this script records the same
live-column diagnostics study7 reports (live, rare, smallest and median standard deviation)
for that reproducible draw, computed on all variants of each assay.

Output: outputs/randproj_diagnostics.csv
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaleup_analyze import load_sae_weights
from study6_conditioning import diagnostics

HERE = Path(__file__).resolve().parent


def main() -> None:
    W_enc, b_dec = load_sae_weights()
    o = HERE / "outputs"
    rows = []
    for a in pd.read_csv(o / "study7_stages_fair.csv").assay:
        d = torch.load(o / "scaleup_stores" / f"{a}.pt", weights_only=False)
        E = d["dense"].float().numpy()
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        G = np.random.default_rng(zlib.crc32(a.encode())).normal(
            scale=1.0 / np.sqrt(Z.shape[1]), size=W_enc.shape).astype(np.float32)
        R = np.maximum((Z - b_dec) @ G, 0.0)
        rows.append(dict(assay=a, **{f"R_{k}": v for k, v in diagnostics(R, len(Z)).items()}))
    r = pd.DataFrame(rows)
    r.to_csv(o / "randproj_diagnostics.csv", index=False)
    print(r.median(numeric_only=True))


if __name__ == "__main__":
    main()
