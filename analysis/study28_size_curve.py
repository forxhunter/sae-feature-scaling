#!/usr/bin/env python3
"""Fitting-size curve for the regression probes (B3 of outputs/prereg_round5.md).

The five test folds of the main analysis are kept. Within each outer fold the rows outside
the test fold are subsampled without replacement to 48, 96, 192 and 384 rows (three draws
per size), and the subsample is split into fitting and validation rows by
study13_main.inner_split. The full size is the stored design and is run again as the
reproduction check. An assay enters a size only if every outer fold leaves that many rows.

Families and representations:
    esm2_l24   ESM-2 650M layer 24: dense input, released InterPLM L1 code
    esmc_b60   ESMC-6B block 60: dense input, pre-Top-k code, released Top-k code

Conventions: the six of the selection pool (z, four floors, centring; the selected
convention follows from them) and z with validation and test values clipped to the fitting
range. The subsampled rows are the same for every representation of a family.

Per representation, size and draw the script also records, averaged over folds: live
latents, latents nonzero on exactly one fitting row, and latents nonzero in test rows and
in no fitting row.

With --check the full-size arms are compared with studies 13 and 15, and the arms at 96
rows and at full size are repeated with the outcome permuted.

Output: outputs/study28/{assay}.csv
        (family, rep, size, draw, conv, r2, spearman, edge, picks, max_test_z, live, single, unseen)
        size 0 is the full size.
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaleup_analyze import load_sae_weights
from study6_conditioning import topk_matrix
from study13_main import K, NESTED_POOL, inner_split, random_folds, run
from study15_interplm import load_sae

HERE = Path(__file__).resolve().parent
SIZES = (48, 96, 192, 384)
DRAWS = 3
CONVS = NESTED_POOL + ("zclip",)
LAYER = 24


def sub_inner(assay, m, d):
    """inner_split applied to a seeded subsample of m rows of the outer training rows."""
    base = zlib.crc32(assay.encode())

    def inner(rest, f, scheme):
        rng = np.random.default_rng([base, m, d, f])
        sub = np.sort(rng.choice(rest, size=m, replace=False))
        return inner_split(sub, f, scheme)

    return inner


def counts(X, assign, inner):
    live, single, unseen = [], [], []
    for f in range(int(assign.max()) + 1):
        te = np.flatnonzero(assign == f)
        tr, _ = inner(np.flatnonzero(assign != f), f, "random")
        c = (X[tr] > 0).sum(axis=0)
        live.append(int((X[tr].std(axis=0) > 0).sum()))
        single.append(int((c == 1).sum()))
        unseen.append(int(((c == 0) & (X[te] > 0).any(axis=0)).sum()))
    return dict(live=float(np.mean(live)), single=float(np.mean(single)), unseen=float(np.mean(unseen)))


def family(assay, fam, reps, y, rows, sizes, permute):
    """reps: list of (name, matrix, sparse flag)."""
    n = len(y)
    if permute:
        y = np.random.default_rng(zlib.crc32(assay.encode()) + 99).permutation(y)
    assign = random_folds(n, 5, 11)
    room = int(np.bincount(assign).max())            # largest test fold
    plan = [(0, 0, None)]
    for m in sizes:
        if n - room >= m:
            plan += [(m, d, sub_inner(assay, m, d)) for d in range(DRAWS)]
    for m, d, inner in plan:
        for name, X, sparse in reps:
            extra = counts(X, assign, inner or inner_split) if (sparse and not permute) else {}
            for r in run(X, y, assign, CONVS, "random", inner=inner):
                rows.append(dict(assay=assay, family=fam, rep=name, size=m, draw=d, n=n, **r, **extra))


def analyse(assay, o, sae60, sae24, permute=False, sizes=SIZES):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    y_all = ref["y"].numpy().astype(np.float64)
    rows = []
    st = torch.load(o / "esm2_stores" / f"{assay}.pt", weights_only=False)
    keep = np.asarray(st["kept_rows"])
    H = st["dense"][LAYER].numpy().astype(np.float32)
    W, be, b = sae24
    Fc = np.maximum((H - b) @ W + be, 0.0).astype(np.float32)
    family(assay, "esm2_l24", [("dense", H, False), ("sae", Fc, True)], y_all[keep], rows, sizes, permute)
    del H, Fc, st
    gc.collect()
    E = ref["dense"].float().numpy()
    W_enc, b_dec = sae60
    Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
    P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
    del Z
    T = topk_matrix(P, K)
    family(assay, "esmc_b60", [("dense", E, False), ("preact", P, True), ("topk", T, True)],
           y_all, rows, sizes, permute)
    del E, P, T
    gc.collect()
    return pd.DataFrame(rows)


def stored(o, assay):
    a = pd.read_csv(o / "study13" / f"{assay}.csv")
    a = a[(a.scheme == "random") & (a.fold_seed == 11) & a.rep.isin(("dense", "preact", "topk"))]
    a = a.assign(family="esmc_b60")[["family", "rep", "conv", "r2"]]
    b = pd.read_csv(o / "study15" / f"{assay}.csv")
    b = b[(b.layer == LAYER) & b.rep.isin(("dense", "sae"))].assign(family="esm2_l24")
    return pd.concat([a, b[["family", "rep", "conv", "r2"]]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: reproduce the stored full-size arms and run the permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae60 = load_sae_weights()
    sae24 = load_sae(LAYER)
    if args.check is not None:
        for assay in args.check:
            d = analyse(assay, o, sae60, sae24, sizes=(96,))
            full = d[d["size"] == 0].merge(stored(o, assay), on=["family", "rep", "conv"], suffixes=("", "_old"))
            assert len(full) == 5 * 8, len(full)
            for conv in ("center", "floor0.25", "nested", "z", "zclip"):
                g = full[full.conv == conv]
                dev = (g.r2 - g.r2_old).abs()
                worst = g.loc[dev.idxmax()]
                print(f"[check] {assay} {conv}: full size against studies 13 and 15, {len(g)} arms, "
                      f"largest |difference| {dev.max():.2e} ({worst.family} {worst.rep})", flush=True)
            s = d[(d["size"] == 96) & (d.conv == "z")].groupby(["family", "rep"]).r2.mean()
            print(f"[check] {assay}: 96 rows, z arm, mean of draws: "
                  + ", ".join(f"{k[1]} {v:+.3f}" for k, v in s.items()), flush=True)
            p = analyse(assay, o, sae60, sae24, permute=True, sizes=(96,))
            for m in (0, 96):
                q = p[(p["size"] == m) & p.conv.isin(("center", "nested", "zclip"))]
                print(f"[check] {assay}: permuted outcome, size {m or 'full'}, bounded arms: "
                      f"max R2 = {q.r2.max():+.3f}, median {q.r2.median():+.3f}", flush=True)
        return
    dst = o / "study28"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in (names[::-1] if args.reverse else names):
        out = dst / f"{assay}.csv"
        if out.exists() or not (o / "esm2_stores" / f"{assay}.pt").exists():
            continue
        d = analyse(assay, o, sae60, sae24)
        if not out.exists():
            d.to_csv(out, index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
