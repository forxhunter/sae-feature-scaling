#!/usr/bin/env python3
"""Counts of the secondary-structure data used by study26_residue_probes.py.

Reads the two source files of the Hugging Face dataset (from the local cache) and the store
written by extract_esm2_ss.py, and prints the counts that the manuscript states.

Output: outputs/ss_store_numbers.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from extract_esm2_ss import MAX_RES, read

O = Path(__file__).resolve().parent / "outputs"


def main() -> None:
    out = []
    for name, lab in (("training_hhblits.csv", "training file"), ("CB513.csv", "CB513 file")):
        d = read(name)
        n = d.seq.str.len()
        out.append(f"{lab}: proteins {len(d):,}; longer than {MAX_RES:,} residues {int((n > MAX_RES).sum())}; "
                   f"kept {int((n <= MAX_RES).sum()):,}")
    p = pd.read_csv(O / "ss_store/proteins.csv")
    z = np.load(O / "ss_store/residues.npz")
    valid, label, prot = z["valid"], z["label"], z["protein"]
    out.append(f"store: proteins {len(p):,} (train {int((p.source == 'train').sum()):,}, "
               f"cb513 {int((p.source == 'cb513').sum()):,}); residues {len(valid):,}; "
               f"share of residues that enter the analysis {valid.mean():.4f}")
    test = np.isin(prot, p.index[p.source == "cb513"].to_numpy()) & valid
    share = np.bincount(label[test], minlength=3) / test.sum()
    with_valid = len(np.unique(prot[test]))
    out.append(f"CB513 in the store: proteins with at least one residue in the analysis {with_valid}; "
               f"residues in the analysis {int(test.sum()):,}; class shares H {share[0]:.4f}, "
               f"E {share[1]:.4f}, C {share[2]:.4f}")
    (O / "ss_store_numbers.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
