#!/usr/bin/env python3
"""Do the coefficient-sign groups mean what their names say?

The method labels features "antagonistic" when their fitted coefficients have
opposite signs for the two objectives, and "shared-positive" when both are
positive. Those are statements about a regression fit, not about the protein. The
interpretability claim needs them to correspond to something real.

There is a test that needs no structure files and no external annotation, because
the libraries contain the answer. At a residue carrying many measured
substitutions, the correlation between the two objectives across those
substitutions says whether that site is a genuine tradeoff site: substitutions
that help one property hurt the other. Sites where the objectives rise and fall
together are the opposite.

So:

* If "antagonistic" means anything, those features should activate preferentially
  at sites where the measured objectives anti-correlate.
* If "shared-positive" means anything, those features should activate
  preferentially at sites where the objectives agree.

Both are checked against a null of size-matched random feature sets drawn from the
features that ever activate on the library, because a group of 30 features drawn at
random will show some apparent preference by chance.

This tests the semantics of the grouping rather than its predictive value, which is
the half of the objective the selection experiments do not address.

Output: outputs/group_semantics.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_single_pass_evaluation import DATASETS

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
N_NULL = 500


def site_tradeoff(man, min_per):
    """Per-site correlation between the two objectives across its substitutions.

    Negative means substitutions at that site trade one objective against the
    other; positive means they move together.
    """
    v = man[man["split"] != "wt"]
    out = {}
    for p, g in v.groupby("position"):
        if len(g) >= min_per:
            a, b = g["obj_A"].to_numpy(), g["obj_B"].to_numpy()
            if a.std() > 0 and b.std() > 0:
                out[int(p)] = float(np.corrcoef(a, b)[0, 1])
    return out


def group_preference(E, pos, idx, site_r):
    """Activation-weighted mean site correlation for a set of features.

    Each variant contributes its site's objective correlation, weighted by how
    strongly the feature set activates on it. A negative value means the set fires
    where the objectives conflict.
    """
    if len(idx) == 0:
        return np.nan
    keep = np.array([p in site_r for p in pos])
    if keep.sum() < 50:
        return np.nan
    w = E[np.ix_(keep, idx)].mean(axis=1)
    r = np.array([site_r[p] for p in pos[keep]])
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return np.nan
    return float((w * r).sum() / w.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--min-per-position", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    groups = pd.read_csv(args.out_dir / "feature_groups.csv")
    groups = groups[(groups.tau_quantile == 0.90) & (groups.representation == "sae")]

    rows = []
    for ds in args.datasets:
        man = pd.read_csv(ROOT / f"outputs/part2/manifests/{ds}.csv")
        v = man[man["split"] != "wt"].reset_index(drop=True)
        pos = v["position"].to_numpy()
        E = torch.load(ROOT / f"outputs/part2/stores/{ds}__sae_pos.pt",
                       map_location="cpu", weights_only=False)["embeddings"].numpy()
        site_r = site_tradeoff(man, args.min_per_position)
        active = np.flatnonzero((E != 0).any(axis=0))
        rng = np.random.default_rng(31337)
        sub = groups[groups.dataset == ds]

        base = np.mean(list(site_r.values()))
        for col, name in (("sp_members", "shared_positive"),
                          ("sn_members", "shared_negative"),
                          ("antagonistic_members", "antagonistic")):
            obs, nulls, sizes = [], [], []
            for s in sub[col].dropna():
                if not isinstance(s, str) or not s:
                    continue
                idx = np.array([int(x) for x in s.split(";") if x != ""])
                if len(idx) == 0:
                    continue
                val = group_preference(E, pos, idx, site_r)
                if not np.isfinite(val):
                    continue
                obs.append(val)
                sizes.append(len(idx))
            if not obs:
                continue
            # Two nulls, because the right one depends on how much the splits share.
            # The matched null averages the same number of draws at the same per-split
            # sizes, which is correct if splits were independent. The splits in fact
            # share members, so a conservative null that draws once at the mean size is
            # also reported; a result is claimed only if it survives that wider one.
            single = []
            k_mean = int(round(np.mean(sizes)))
            for _ in range(N_NULL):
                vals = []
                for k in sizes:
                    pick = rng.choice(active, size=min(k, len(active)), replace=False)
                    v = group_preference(E, pos, pick, site_r)
                    if np.isfinite(v):
                        vals.append(v)
                if vals:
                    nulls.append(float(np.mean(vals)))
                pick = rng.choice(active, size=min(k_mean, len(active)), replace=False)
                v = group_preference(E, pos, pick, site_r)
                if np.isfinite(v):
                    single.append(v)
            o, nu, sg = float(np.mean(obs)), np.array(nulls), np.array(single)
            rows.append(dict(
                dataset=ds, group=name, mean_group_size=float(np.mean(sizes)),
                n_splits=len(obs), n_sites=len(site_r),
                mean_site_correlation=float(base), observed=o,
                null_mean=float(nu.mean()), null_sd=float(nu.std(ddof=1)),
                z=(o - nu.mean()) / nu.std(ddof=1) if nu.std(ddof=1) > 0 else np.nan,
                p_matched=float((nu <= o).mean()),
                p_conservative=float((sg <= o).mean()),
            ))
            print(f"  [{ds}] {name:16s} obs={o:+.4f} null={nu.mean():+.4f}"
                  f" p_matched={rows[-1]['p_matched']:.3f}"
                  f" p_cons={rows[-1]['p_conservative']:.3f}", flush=True)
        del E

    d = pd.DataFrame(rows)
    d.to_csv(args.out_dir / "group_semantics.csv", index=False)
    print("\nActivation-weighted site correlation between the two objectives\n")
    print(d[["dataset", "group", "mean_group_size", "observed", "null_mean", "z",
             "p_matched", "p_conservative"]].round(4).to_string(index=False))
    print("\nFor the labels to be meaningful, antagonistic features should sit below "
          "their null\n(firing where objectives conflict) and shared-positive above it.")
    print("\nwrote group_semantics.csv")


if __name__ == "__main__":
    main()
