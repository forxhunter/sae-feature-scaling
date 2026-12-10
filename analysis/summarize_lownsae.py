#!/usr/bin/env python3
"""Summary of the LowNSAE re-analysis (study18): SAE minus fine-tuned ESM-2 test Spearman.

For every dataset, training size and scaling convention, the mean test Spearman over the 9
seed-rerun combinations for the SAE and the fine-tuned ESM-2 probes (as the original paper
averages), their difference, and whether the sign of the difference under StandardScaler is
the same under the other conventions.

Writes outputs/lownsae_summary.csv and outputs/lownsae_numbers.txt
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("RESULTS_DIR", HERE / "outputs"))


def main():
    f = O / "lownsae_results.csv"
    d = pd.read_csv(f) if f.exists() else pd.concat(
        [pd.read_csv(p) for p in sorted((O / "lownsae").glob("*_results.csv"))])
    g = d.groupby(["dataset", "conv", "train_size", "model"]).test_spearman.mean().unstack("model")
    g["diff"] = g["sae"] - g["ft"]
    g = g.reset_index()
    g.to_csv(O / "lownsae_summary.csv", index=False)
    out = []
    piv = g.pivot_table(index=["dataset", "train_size"], columns="conv", values="diff")
    out.append("SAE minus fine-tuned ESM-2, mean test Spearman over 9 runs")
    out.append(piv.round(3).to_string())
    std = piv["standard"]
    for c in ("center", "floor25", "clip_rare", "selected"):
        same = int((np.sign(piv[c]) == np.sign(std)).sum())
        out.append(f"{c:10s} sign agrees with StandardScaler in {same} of {len(piv)} cells; "
                   f"median |change| {np.median(np.abs(piv[c] - std)):.4f}, max {np.max(np.abs(piv[c] - std)):.4f}")
    for c in ("standard", "center", "floor25", "clip_rare", "selected"):
        out.append(f"{c:10s} SAE ahead in {int((piv[c] > 0).sum())} of {len(piv)} cells")
    for c in ("standard", "center", "floor25", "clip_rare", "selected"):
        x = g[g.conv == c]
        out.append(f"{c:10s} mean SAE - ft over cells {x['diff'].mean():+.4f}; training size <= 24 "
                   f"{x[x.train_size <= 24]['diff'].mean():+.4f}; >= 96 {x[x.train_size >= 96]['diff'].mean():+.4f}")
    sel = d[d.conv == "selected"]["mode"].value_counts(normalize=True)
    out.append("selected convention chosen: " + ", ".join(f"{k} {v:.2f}" for k, v in sel.items()))
    lev = d.groupby(["conv", "model"]).test_spearman.mean().unstack("model")
    out.append("\nMean test Spearman over all cells\n" + lev.round(4).to_string())
    text = "\n".join(out)
    (O / "lownsae_numbers.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
