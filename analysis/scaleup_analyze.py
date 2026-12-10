#!/usr/bin/env python3
"""Does between-variant variance predict the cost of sparse recoding? Tested at scale.

The four-library study found that a dense
representation from the same layer beat the sparse code in all eight library-objective
pairs, and localized the loss to the variance *between* variants, which is the only
component a ranking can use. It then proposed that the cost grows with how much context
the candidates share, and a manipulation refuted the second half of that: narrowing the
mutated window reduced what the sparse code preserved, exactly as predicted, but did not
widen the dense advantage.

The weakness was the design, not necessarily the idea. Only one of the four libraries had
a low between-variant share, so the informative end of the relationship rested on a single
point, and a window manipulation inside one protein cannot separate the effect from
everything else that changes when a library is cut down.

Here the relationship is tested across eighty-six assays chosen to span the design
variable. Each contributes one observation:

    coverage              mutated residues over construct length, known before any model
                          is run, and the thing that sets how much context is shared
    between_share         fraction of representation energy that varies between variants
    r2_dense / r2_zscored / r2_preact / r2_topk
                          held-out R^2 at each stage of the encoding
    gap                   r2_dense minus r2_topk, the endpoint

Stages are recorded rather than the endpoint alone, because a four-library decomposition
showed the endpoint is misleading about its own cause. The per-token z-score costs almost
nothing, and the top-k step *improves* prediction rather than degrading it, since zeroing
sixteen thousand small activations regularizes a design the solver would otherwise overfit.
Scaling up a single dense-minus-sparse number would therefore confirm a real effect while
attributing it to the wrong step, and the advice that follows would be wrong too: under a
sparsity attribution the fix is to raise k, which the decomposition says makes matters
worse.

The claim is that gap grows as between_share falls. With forty-two assays below 0.50
coverage, against one before, the regression has something to fit.

Output: outputs/scaleup_results.csv
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from run_single_pass_evaluation import ALPHA_GRID, RidgePath

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else np.nan


def sae_stages(E, W_enc, b_dec, k=64):
    """Reproduce the encoder's three steps, returning each intermediate.

    Kept identical to peer_embedding_benchmark.esmc_sae.ESMCSAELayer.forward: per-token
    z-score over the model dimensions, subtract the decoder bias, project, rectify, keep
    the k largest.
    """
    mu = E.mean(axis=1, keepdims=True)
    sd = E.std(axis=1, keepdims=True)
    Z = ((E - mu) / (sd + 1e-5)).astype(np.float32)
    P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
    idx = np.argpartition(-P, k, axis=1)[:, :k]
    T = np.zeros_like(P)
    np.put_along_axis(T, idx, np.take_along_axis(P, idx, axis=1), axis=1)
    return Z, P, T


def load_sae_weights():
    from safetensors.torch import load_file
    d = load_file(ROOT / "models/sae6b-layer60/layer_60.safetensors")
    return d["W_enc"].float().numpy(), d["b_dec"].float().numpy()


def densify(idx, val, dim):
    n = idx.shape[0]
    out = np.zeros((n, dim), dtype=np.float32)
    rows = np.repeat(np.arange(n), idx.shape[1])
    cols = idx.numpy().astype(np.int64).reshape(-1)
    cols[cols < 0] += dim                      # int16 wraps above 32767
    out[rows, cols] = val.numpy().astype(np.float32).reshape(-1)
    return out


def fit_r2(X, y, folds, rng):
    """Held-out R^2 with the penalty chosen inside each fold."""
    n = len(y)
    assign = rng.permutation(n) % folds
    pred = np.zeros(n)
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        rest = np.flatnonzero(assign != f)
        cut = max(2, int(0.85 * len(rest)))
        tr, va = rest[:cut], rest[cut:]
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        live = sd > 0
        if live.sum() < 2:
            return np.nan
        Z = np.ascontiguousarray(((X[:, live] - mu[live]) / sd[live]).astype(np.float64))
        path = RidgePath(Z[tr])
        c = y[tr].mean()
        best = None
        for a in ALPHA_GRID:
            w = path.coef(y[tr] - c, a)
            s = r2(y[va], Z[va] @ w + c)
            if best is None or s > best[0]:
                best = (s, w)
        pred[te] = Z[te] @ best[1] + c
        del Z, path
    return r2(y, pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    W_enc, b_dec = load_sae_weights()
    meta = pd.read_csv(args.out_dir / "scaleup_assays.csv").set_index("assay")
    store_dir = args.out_dir / "scaleup_stores"
    rows = []

    for p in sorted(store_dir.glob("*.pt")):
        assay = p.stem
        d = torch.load(p, map_location="cpu", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        ok = np.isfinite(y) & np.isfinite(E).all(axis=1)
        E, y = E[ok], y[ok]
        if len(y) < 200 or y.std() == 0:
            del d, E
            gc.collect()
            continue

        # How much of the representation varies between variants at all. A component
        # shared by every candidate carries no information about which is better.
        centred = E - E.mean(axis=0)
        between = float((centred ** 2).sum(axis=1).mean())
        total = float((E ** 2).sum(axis=1).mean())
        share = between / total if total > 0 else np.nan

        Z, P, T = sae_stages(E, W_enc, b_dec)
        live = T.std(axis=0) > 0
        r_dense = fit_r2(E, y, args.folds, np.random.default_rng(11))
        r_z = fit_r2(Z, y, args.folds, np.random.default_rng(11))
        del Z
        gc.collect()
        r_pre = fit_r2(P[:, live], y, args.folds, np.random.default_rng(11))
        del P
        gc.collect()
        r_top = fit_r2(T[:, live], y, args.folds, np.random.default_rng(11))

        rows.append(dict(
            assay=assay, n=len(y),
            coverage=float(meta.loc[assay, "coverage"]) if assay in meta.index else np.nan,
            length=int(meta.loc[assay, "length"]) if assay in meta.index else -1,
            between_share=share, live_features=int(live.sum()),
            dead_fraction=1 - live.sum() / T.shape[1],
            r2_dense=r_dense, r2_zscored=r_z, r2_preact=r_pre, r2_topk=r_top,
            gap=r_dense - r_top,
            cost_zscore=r_dense - r_z, cost_encode=r_z - r_pre, cost_topk=r_pre - r_top))
        print(f"  {assay[:40]:40s} cov={rows[-1]['coverage']:.2f} "
              f"share={share:.3f} dense={r_dense:+.3f} top-k={r_top:+.3f} "
              f"gap={r_dense - r_top:+.3f}", flush=True)
        del d, E, T, centred
        gc.collect()

    r = pd.DataFrame(rows)
    r.to_csv(args.out_dir / "scaleup_results.csv", index=False)
    r = r.dropna(subset=["gap", "between_share", "coverage"])
    if len(r) < 10:
        print(f"\nonly {len(r)} assays analysed so far; rerun when extraction completes")
        return

    print("\n" + "=" * 72)
    print(f"MAJOR 1: does the sparse-coding cost grow as shared context grows?  "
          f"n={len(r)} assays\n")
    for lab, x in (("between-variant share", r.between_share),
                   ("coverage", r.coverage)):
        s = stats.spearmanr(x, r.gap)
        print(f"  gap vs {lab:24s} rho={s.statistic:+.3f}  p={s.pvalue:.2e}")
    print("\n  a negative rho means: less varying signal -> larger dense advantage,")
    print("  which is the direction the mechanism predicts\n")

    band = pd.cut(r.between_share, [0, .2, .4, .6, .8, 1.01])
    print(r.groupby(band, observed=True).agg(
        n_assays=("assay", "size"), mean_gap=("gap", "mean"),
        mean_r2_dense=("r2_dense", "mean"), mean_r2_topk=("r2_topk", "mean"),
        mean_dead=("dead_fraction", "mean")).round(3).to_string())
    print(f"\n  dense beats sparse on {int((r.gap > 0).sum())}/{len(r)} assays")
    print("\nWhere the loss actually happens, mean over assays\n")
    for c, lab in (("cost_zscore", "per-token z-score"),
                   ("cost_encode", "encode + rectify"),
                   ("cost_topk", "top-k sparsify")):
        if c in r:
            print(f"  {lab:22s} {r[c].mean():+.3f}   "
                  f"(harms on {int((r[c] > 0).sum())}/{len(r)} assays)")
    if "cost_topk" in r:
        s2 = stats.spearmanr(r.between_share, r.cost_encode)
        print(f"\n  encode cost vs between-variant share: rho={s2.statistic:+.3f} "
              f"p={s2.pvalue:.2e}")
    print("\nwrote scaleup_results.csv")


if __name__ == "__main__":
    main()
