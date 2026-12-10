#!/usr/bin/env python3
"""Agreement between the stored Top-k codes and the codes recomputed by the analysis.

The stores hold the Top-k code produced by the released SAE module in float16 during
extraction (indices and values). Every analysis recomputes the code from the stored dense
activation in float32. A correlation above 0.999 between the two is
dominated by large activations. This script compares them entry by entry, and separately
for the rare latents of the Top-k code.

Output: outputs/stored_code_agreement.csv (one row per assay)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaleup_analyze import load_sae_weights
from study6_conditioning import topk_matrix

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def main() -> None:
    W_enc, b_dec = load_sae_weights()
    rows = []
    for assay in sorted(pd.read_csv(OUT / "study7_stages_fair.csv").assay):
        d = torch.load(OUT / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        E = d["dense"].float().numpy()
        n = len(E)
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        T = topk_matrix(np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32), 64)
        S = np.zeros_like(T)
        idx = d["sae_idx"].numpy().astype(np.int64) % 65536   # int16 storage wraps above 32767
        np.put_along_axis(S, idx, d["sae_val"].float().numpy(), axis=1)
        same = (T > 0) == (S > 0)
        cnt = (T > 0).sum(0)
        rare = (cnt > 0) & (cnt < 0.01 * n)
        both = (T > 0) & (S > 0)
        rel = np.abs(T[both] - S[both]) / np.abs(T[both])
        rel_rare = np.abs(T[:, rare][both[:, rare]] - S[:, rare][both[:, rare]]) / np.abs(
            T[:, rare][both[:, rare]])
        rows.append(dict(
            assay=assay, n=n, rare_latents=int(rare.sum()),
            rows_identical_support=float(same.all(1).mean()),
            entry_overlap=float(both.sum() / (T > 0).sum()),
            rare_latents_identical_support=float(same[:, rare].all(0).mean()),
            rare_entry_overlap=float(both[:, rare].sum() / max((T[:, rare] > 0).sum(), 1)),
            relerr_median=float(np.median(rel)), relerr_p99=float(np.quantile(rel, 0.99)),
            rare_relerr_median=float(np.median(rel_rare)) if rel_rare.size else np.nan,
            rare_relerr_p99=float(np.quantile(rel_rare, 0.99)) if rel_rare.size else np.nan,
            corr=float(np.corrcoef(T[both], S[both])[0, 1])))
        print(assay, {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in rows[-1].items() if k != "assay"}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "stored_code_agreement.csv", index=False)


if __name__ == "__main__":
    main()
