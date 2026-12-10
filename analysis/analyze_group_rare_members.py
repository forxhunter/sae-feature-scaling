#!/usr/bin/env python3
"""Rare latents among the members of the feature groups of the two-objective analysis.

The group scores of that analysis average z-scored activations of the Top-k code and
could inherit the rare-latent artefact. This script counts, for
every library, split and threshold quantile, how many members of the shared-positive,
shared-negative and antagonistic groups are rare, with rare defined as in the 84-assay
analysis: nonzero on fewer than 1% of the fitting (training) variants of the split. The
count over the whole library is given beside it.

Group members are read from outputs/feature_groups.csv, where they are stored as indices
into the 16,384 latents. The training partition of each split is regenerated with the
permutation of run_single_pass_evaluation.run_split and checked against outputs/splits/;
the number of live latents is checked against the stored n_features.

Output: outputs/group_rare_members.csv and outputs/group_rare_members.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from run_single_pass_evaluation import DATASETS, ROOT, TRAIN_FRAC, load_dataset

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
GROUPS = (("shared_positive", "sp_members"), ("shared_negative", "sn_members"),
          ("antagonistic", "antagonistic_members"))


def members(cell):
    return np.array([int(x) for x in str(cell).split(";") if x not in ("", "nan")], dtype=int)


def main() -> None:
    fg = pd.read_csv(O / "feature_groups.csv")
    fg = fg[fg.representation == "sae"]
    rows, lines = [], []
    P = lines.append
    for ds in DATASETS:
        data = load_dataset(ds, ROOT / "outputs/part2/manifests", ROOT / "outputs/part2/stores", O)
        X = data["sae"].tocsc()
        n = data["n"]
        act_all = np.diff(X.indptr)                       # nonzero count per latent, whole library
        rare_all = (act_all > 0) & (act_all < 0.01 * n)
        P(f"{ds}: {n} variants; latents nonzero on at least one variant {int((act_all > 0).sum())}, "
          f"of which rare over the whole library {int(rare_all.sum())}")
        Xr = data["sae"].tocsr()
        for seed in sorted(fg[fg.dataset == ds].seed.unique()):
            perm = np.random.default_rng(int(seed)).permutation(n)
            idx_tr = np.sort(perm[: int(TRAIN_FRAC * n)])
            split = pd.read_csv(O / "splits" / f"{ds}__seed{seed}.csv")
            if not np.array_equal(np.flatnonzero(split.partition.values == "train"), idx_tr):
                raise RuntimeError(f"{ds} seed {seed}: training partition not reproduced")
            Xtr = Xr[idx_tr]
            act_tr = np.asarray((Xtr > 0).sum(axis=0)).ravel()
            mean = np.asarray(Xtr.mean(axis=0)).ravel()
            sq = np.asarray(Xtr.multiply(Xtr).mean(axis=0)).ravel()
            live = (sq - mean ** 2) > 0
            rare_tr = live & (act_tr < 0.01 * len(idx_tr))
            for _, g in fg[(fg.dataset == ds) & (fg.seed == seed)].iterrows():
                # A latent with one constant nonzero value has zero variance in exact
                # arithmetic only; the stored count comes from np.std on the dense matrix.
                if abs(int(live.sum()) - int(g.n_features)) > 2:
                    raise RuntimeError(f"{ds} seed {seed}: {int(live.sum())} live latents here, "
                                       f"{int(g.n_features)} stored")
                for name, col in GROUPS:
                    m = members(g[col])
                    if len(m) and not (act_tr[m] > 0).all():
                        raise RuntimeError(f"{ds} seed {seed} {name}: a member is not active in training")
                    rows.append(dict(dataset=ds, seed=int(seed), tau_quantile=g.tau_quantile, group=name,
                                     n_members=len(m), n_rare_train=int(rare_tr[m].sum()),
                                     n_rare_library=int(rare_all[m].sum()),
                                     median_support=float(np.median(act_tr[m] / len(idx_tr))) if len(m) else np.nan,
                                     min_support=float((act_tr[m] / len(idx_tr)).min()) if len(m) else np.nan,
                                     live=int(live.sum()), rare_live=int(rare_tr.sum())))
        del data, X, Xr
    d = pd.DataFrame(rows)
    d.to_csv(O / "group_rare_members.csv", index=False)
    P("")
    P("Members that are rare (nonzero on fewer than 1% of the training variants of the split), "
      "summed over 20 splits")
    for (ds, tq, name), g in d.groupby(["dataset", "tau_quantile", "group"], sort=False):
        tot = int(g.n_members.sum())
        P(f"{ds} tau quantile {tq:.2f} {name}: members {tot} (mean {g.n_members.mean():.1f} per split), "
          f"rare in training {int(g.n_rare_train.sum())}"
          + (f" ({100 * g.n_rare_train.sum() / tot:.1f}%)" if tot else "")
          + f", rare over the library {int(g.n_rare_library.sum())}"
          + (f"; median support of a member {g.median_support.median():.3f}, smallest {g.min_support.min():.4f}"
             if tot else ""))
    P("")
    for ds, g in d.groupby("dataset", sort=False):
        one = g.drop_duplicates("seed")
        P(f"{ds}: live latents per split, mean {one.live.mean():.1f}; of these rare, mean "
          f"{one.rare_live.mean():.1f} ({100 * one.rare_live.sum() / one.live.sum():.1f}%)")
    sub = d[(d.tau_quantile == 0.90) & d.group.isin(("shared_positive", "antagonistic"))]
    P(f"all libraries, tau quantile 0.90, shared-positive and antagonistic groups: "
      f"{int(sub.n_rare_train.sum())} rare of {int(sub.n_members.sum())} members "
      f"({100 * sub.n_rare_train.sum() / sub.n_members.sum():.1f}%)")
    (O / "group_rare_members.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
