#!/usr/bin/env python3
"""How much of each group's activation weight sits on a single residue.

The group-semantics statistic is an activation-weighted mean of site correlations, so a
group whose weight falls on one residue reports that residue's correlation rather than
anything about the group. The manuscript states that one KRAS residue carries 76% of the
antagonistic weight. That figure was computed once and quoted without being released;
this script regenerates it, for every library and group, with the same per-split
membership and the same weighting as analyze_group_semantics.py.

Concentration is the share of a split's clipped mean activation that falls on its single
largest residue, averaged over splits. The pooled share, which sums weights across splits
before taking the maximum, is reported alongside it.

Output: outputs/group_concentration.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_group_semantics import group_preference, site_tradeoff

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
GROUPS = (("sp_members", "shared_positive"), ("sn_members", "shared_negative"),
          ("antagonistic_members", "antagonistic"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--min-per-position", type=int, default=8)
    args = ap.parse_args()

    groups = pd.read_csv(args.out_dir / "feature_groups.csv")
    groups = groups[(groups.tau_quantile == 0.90) & (groups.representation == "sae")]
    rows = []
    for ds in sorted(groups.dataset.unique()):
        man = pd.read_csv(ROOT / f"outputs/part2/manifests/{ds}.csv")
        v = man[man["split"] != "wt"].reset_index(drop=True)
        pos = v["position"].to_numpy()
        site_r = site_tradeoff(man, args.min_per_position)
        keep = np.array([p in site_r for p in pos])
        E = torch.load(ROOT / f"outputs/part2/stores/{ds}__sae_pos.pt",
                       map_location="cpu", weights_only=False)["embeddings"].numpy()
        sub = groups[groups.dataset == ds]
        for col, name in GROUPS:
            per, pooled, stat, stat_drop = [], pd.Series(dtype=float), [], []
            for s in sub[col].dropna():
                idx = np.array([int(x) for x in str(s).split(";") if x])
                if len(idx) == 0:
                    continue
                w = np.clip(E[np.ix_(keep, idx)].mean(axis=1), 0, None)
                if w.sum() <= 0:
                    continue
                wp = pd.Series(w).groupby(pos[keep]).sum()
                per.append(wp.max() / wp.sum())
                pooled = pooled.add(wp, fill_value=0)
                # The localization statistic with and without this split's dominant
                # residue; the SI quotes the KRAS antagonistic pair (-0.242 -> -0.044).
                full = group_preference(E, pos, idx, site_r)
                if np.isfinite(full):
                    stat.append(full)
                    stat_drop.append(group_preference(
                        E, pos, idx, {q: r for q, r in site_r.items() if q != wp.idxmax()}))
            if not per:
                continue
            rows.append(dict(dataset=ds, group=name, n_splits=len(per),
                             mean_top_residue_share=float(np.mean(per)),
                             pooled_top_residue_share=float(pooled.max() / pooled.sum()),
                             pooled_top_residue=int(pooled.idxmax()),
                             statistic=float(np.mean(stat)) if stat else np.nan,
                             statistic_without_top_residue=float(np.nanmean(stat_drop))
                             if stat_drop else np.nan))
        del E
        print(f"  [{ds}] done", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(args.out_dir / "group_concentration.csv", index=False)
    print(d.to_string(index=False))
    print("\nwrote group_concentration.csv")


if __name__ == "__main__":
    main()
