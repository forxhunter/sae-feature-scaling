#!/usr/bin/env python3
"""Library composition, read from the processed manifests.

tab:datasets prints construct lengths, mutated-position counts, position ranges, and the
correlation between the two objectives. They were read from the manifests while the
table was built and never written out, so verify_tables.py recorded them as uncheckable.
This writes them out.

Positions in the manifests are zero-based; the table and the text use one-based residue
numbers, so the range is reported one-based.

Output: outputs/dataset_composition.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/part2/manifests")
    args = ap.parse_args()

    rows = []
    for f in sorted(args.manifest_dir.glob("*.csv")):
        if f.name.startswith("_"):
            continue                       # _substrates.csv is a lookup, not a library
        m = pd.read_csv(f)
        wt = m.loc[m["split"] == "wt", "sequence"].iloc[0]
        v = m[m["split"] != "wt"]
        rows.append(dict(dataset=f.stem, n_variants=len(v), length=len(str(wt)),
                         n_positions=int(v.position.nunique()),
                         first_position=int(v.position.min()) + 1,
                         last_position=int(v.position.max()) + 1,
                         r_objectives=float(np.corrcoef(v.obj_A, v.obj_B)[0, 1])))
    d = pd.DataFrame(rows)
    d.to_csv(args.out_dir / "dataset_composition.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
