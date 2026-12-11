#!/usr/bin/env python3
"""Magnitude of the rare latents of the released InterPLM L1 codes (B1 of outputs/prereg_round5.md).

The clipping test of study15 shows that the loss of the L1 codes under z-scoring comes from
latents that are nonzero on fewer than 1% of the fitting rows. This script asks which of
those latents carry it, by the size of their activations.

For each fold, on the fitting rows only:
    rare      nonzero on fewer than 1% of the fitting rows (the rule of study13_main.fold_fit)
    ratio     largest activation of the latent divided by the median of all nonzero
              activations of the code
    bins      ratio below 0.01, 0.01 to 0.1, 0.1 to 1, and 1 or more

Arms (z-scoring fitted on the fitting rows in every one):
    z, center, zclip, zclip_rare, zclip_common    stored by study15; repeated as reference
    zclip_{rare,common}_m{0..3}                   clip validation and test values of one cell
    zclip_rare_lt0.1, zclip_rare_lt1              clip rare latents with ratio below 0.1 / 1
    sae_thr{tau} under z and center               activations below tau times the median
                                                  nonzero activation of the assay set to zero

Folds, validation split, penalty grid and fits are those of study13_main.py and
study15_interplm.py (random folds, seed 11).

With --check the stored arms of study15 are compared and every arm is repeated with the
outcome permuted.

Output: outputs/study27/{assay}.csv         (layer, rep, conv, r2, spearman, edge)
        outputs/study27/{assay}__cells.csv  (layer, fold, cell: counts and exceedances)
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import study13_main as s13
from study13_main import inner_split, random_folds, run
from study15_interplm import LAYERS, load_sae

HERE = Path(__file__).resolve().parent
EDGES = (0.0, 0.01, 0.1, 1.0, np.inf)
TAUS = (1e-3, 1e-2, 1e-1)
STORED = ("z", "center", "zclip", "zclip_rare", "zclip_common")


def cell_stats(Xl):
    """Rare flag and magnitude ratio of every live column, from the fitting rows."""
    ratio = Xl.max(axis=0) / float(np.median(Xl[Xl > 0]))
    rare = (Xl > 0).sum(axis=0) < 0.01 * len(Xl)
    return rare, ratio


def mask(rare_wanted, lo, hi):
    def f(Xl):
        rare, ratio = cell_stats(Xl)
        return (rare == rare_wanted) & (ratio >= lo) & (ratio < hi)
    return f


MASKS = {}
for i in range(4):
    MASKS[f"zclip_rare_m{i}"] = mask(True, EDGES[i], EDGES[i + 1])
    MASKS[f"zclip_common_m{i}"] = mask(False, EDGES[i], EDGES[i + 1])
MASKS["zclip_rare_lt0.1"] = mask(True, 0.0, 0.1)
MASKS["zclip_rare_lt1"] = mask(True, 0.0, 1.0)
s13.CLIP_MASKS.update(MASKS)
CONVS = STORED + tuple(MASKS)


def cells(Fc, assign):
    """Per fold and cell: latents, held-out entries above the fitting maximum, their factor."""
    rows = []
    for f in range(int(assign.max()) + 1):
        te = np.flatnonzero(assign == f)
        tr, va = inner_split(np.flatnonzero(assign != f), f, "random")
        Xtr = Fc[tr]
        live = Xtr.std(axis=0) > 0
        Xl = Xtr[:, live]
        rare, ratio = cell_stats(Xl)
        top = Xl.max(axis=0)
        held = Fc[np.concatenate([va, te])][:, live]
        over = held > top
        fac = np.where(over, held / top, np.nan)
        for kind, flag in (("rare", rare), ("common", ~rare)):
            for i in range(4):
                c = flag & (ratio >= EDGES[i]) & (ratio < EDGES[i + 1])
                v = fac[:, c]
                v = v[np.isfinite(v)]
                rows.append(dict(fold=f, cell=f"{kind}_m{i}", latents=int(c.sum()),
                                 n_fit=len(tr), n_held=len(held),
                                 median_nonzero=float(np.median(Xl[Xl > 0])),
                                 exceed=int(over[:, c].sum()),
                                 exceed_latents=int(over[:, c].any(axis=0).sum()),
                                 factor_median=float(np.median(v)) if len(v) else np.nan,
                                 factor_p90=float(np.quantile(v, 0.9)) if len(v) else np.nan))
    return rows


def analyse(assay, o, sae, permute=False, layers=LAYERS):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    st = torch.load(o / "esm2_stores" / f"{assay}.pt", weights_only=False)
    keep = np.asarray(st["kept_rows"])
    y = ref["y"].numpy().astype(np.float64)[keep]
    if permute:
        y = np.random.default_rng(zlib.crc32(assay.encode()) + 99).permutation(y)
    assign = random_folds(len(y), 5, 11)
    rows, crow = [], []
    for L in layers:
        H = st["dense"][L].numpy().astype(np.float32)
        W, be, b = sae[L]
        Fc = np.maximum((H - b) @ W + be, 0.0).astype(np.float32)
        del H
        for r in run(Fc, y, assign, CONVS, "random"):
            rows.append(dict(assay=assay, layer=L, rep="sae", **r))
        if not permute:
            crow += [dict(assay=assay, layer=L, **c) for c in cells(Fc, assign)]
        med = float(np.median(Fc[Fc > 0]))
        for tau in TAUS:
            X = np.where(Fc >= tau * med, Fc, 0.0).astype(np.float32)
            for r in run(X, y, assign, ("z", "center"), "random"):
                rows.append(dict(assay=assay, layer=L, rep=f"sae_thr{tau:g}", **r))
            del X
        del Fc
        gc.collect()
    return pd.DataFrame(rows), pd.DataFrame(crow)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: reproduce the stored arms of study15 and run the permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae = {L: load_sae(L) for L in LAYERS}
    if args.check is not None:
        for assay in args.check:
            d, c = analyse(assay, o, sae)
            old = pd.read_csv(o / "study15" / f"{assay}.csv")
            old = old[(old.rep == "sae") & old.conv.isin(STORED)][["layer", "conv", "r2"]]
            m = d[(d.rep == "sae") & d.conv.isin(STORED)].merge(old, on=["layer", "conv"], suffixes=("", "_old"))
            assert len(m) == 15, len(m)
            for conv in STORED:
                dev = (m[m.conv == conv].r2 - m[m.conv == conv].r2_old).abs().max()
                print(f"[check] {assay} {conv}: against study15, 3 layers, largest |difference| {dev:.2e}",
                      flush=True)
            n = c.groupby(["layer", "fold"]).latents.sum()
            print(f"[check] {assay}: cells per fold cover {int(n.min())} to {int(n.max())} live latents; "
                  f"rare per bin {c[c.cell.str.startswith('rare')].groupby('cell').latents.sum().tolist()}",
                  flush=True)
            p, _ = analyse(assay, o, sae, permute=True)
            print(f"[check] {assay}: permuted outcome, {len(p)} arms: max R2 = {p.r2.max():+.3f}, "
                  f"median {p.r2.median():+.3f}", flush=True)
        return
    dst = o / "study27"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        out = dst / f"{assay}.csv"
        if out.exists() or not (o / "esm2_stores" / f"{assay}.pt").exists():
            continue
        d, c = analyse(assay, o, sae)
        c.to_csv(dst / f"{assay}__cells.csv", index=False)
        d.to_csv(out, index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
