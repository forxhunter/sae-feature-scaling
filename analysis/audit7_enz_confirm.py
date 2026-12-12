"""Run A1 of outputs/audit_round7_plan.md: the enzyme-function classifier on 20 new splits.

Data, labels, classifier and arms are those of audit6_enz_probe.py. The splits are
`StratifiedShuffleSplit(test_size=0.2)` with seeds 100 to 119, none of which was used in
round 6. Padded pooling: all eight arms. Residue pooling: binary, std, std_clip, center.
The script appends to its output after every split and skips splits that are already there.

Usage:  gpuq run --mem 0 --ncpu 3 -- python audit7_enz_confirm.py padded|residues
Input:  outputs/audit6_enz/meta.csv, weights_padded.npy, weights_residues.npy
Output: outputs/audit7_enz/confirm_padded.csv, confirm_residues.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit6_enz_probe import OUT as IN, binarize, labels, one_run

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_enz"
SEEDS = tuple(range(100, 120))
ARMS = {"padded": ("binary", "std", "std_clip", "center", "none", "comb_all", "comb_train", "comb_train_clip"),
        "residues": ("binary", "std", "std_clip", "center")}


def main() -> None:
    pooling = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"confirm_{pooling}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    meta = pd.read_csv(IN / "meta.csv")
    keep, y = labels(meta)
    W = np.load(IN / f"weights_{pooling}.npy")
    W, B = W[keep], binarize(W)[keep]
    for seed in SEEDS:
        if len(done) and (done["seed"] == seed).sum() == len(ARMS[pooling]):
            continue
        done = pd.concat([done[done["seed"] != seed] if len(done) else done,
                          pd.DataFrame(one_run(W, B, y, pooling, seed, arms=ARMS[pooling]))], ignore_index=True)
        done.to_csv(path, index=False)
    print("wrote", path, len(done), "rows", flush=True)


if __name__ == "__main__":
    main()
