#!/usr/bin/env python3
"""The sparsity level k crossed with the scaling conventions, and k selected inside the folds.

The k sweep and the bounded conventions had not been combined, and
no k had been selected without using the test folds. study13_main.py runs the sweep under
z-scoring and one floor, at fixed k. Here, for the block-60 SAE and the folds of study13
(random, seed 11, random 15% validation):

  for every k in KS (1 ... 4,096 and the full code) and every convention of the nested pool
  (z-scoring, four floors, centring) the ridge probe is fitted on the fitting rows, its
  penalty selected on the validation rows, and its validation R2 and test predictions kept.

Arms written, each scored on pooled out-of-fold predictions:

  kind=fixed    k fixed; conv fixed, or conv = "nested" (convention selected on validation)
  kind=nested_k k selected on validation in each fold; conv fixed, or conv = "nested"
                (k and convention selected jointly)

Selection uses validation rows only, so the nested arms can be compared with the dense
input, the full pre-Top-k code and the released k = 64 code of study13 without selection
on the test data. The k = 64 and full-code arms repeat study13 and are compared with it
under --check.

Output: outputs/study23/{assay}.csv (kind, k, conv, r2, spearman, picks)
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scaleup_analyze import load_sae_weights
from study6_conditioning import r2, topk_matrix
from study13_main import KS, NESTED_POOL, fold_fit, inner_split, random_folds

HERE = Path(__file__).resolve().parent
FULL_K = 16384


def score(y, p):
    rho = stats.spearmanr(y, p).statistic if np.std(p) > 0 else np.nan
    return r2(y, p), rho


def analyse(assay, o, sae, permute=False, ks=KS):
    W_enc, b_dec = sae
    d = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    E = d["dense"].float().numpy()
    y = d["y"].numpy().astype(np.float64)
    n = len(y)
    if permute:
        y = np.random.default_rng(zlib.crc32(assay.encode()) + 99).permutation(y)
    Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
    P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
    del E, Z
    assign = random_folds(n, 5, 11)
    splits = []
    for f in range(5):
        te = np.flatnonzero(assign == f)
        tr, va = inner_split(np.flatnonzero(assign != f), f, "random")
        splits.append((tr, va, te))
    val = np.full((len(ks), len(NESTED_POOL), 5), -np.inf)
    pred = np.zeros((len(ks), len(NESTED_POOL), n))
    for i, k in enumerate(ks):
        X = P if k == FULL_K else topk_matrix(P, k)
        for f, (tr, va, te) in enumerate(splits):
            for j, c in enumerate(NESTED_POOL):
                val[i, j, f], pred[i, j, te], _, _ = fold_fit(X, y, tr, va, te, c, n)
        if X is not P:
            del X
        gc.collect()
    rows = []

    def add(kind, k, conv, p, picks=""):
        a, b = score(y, p)
        rows.append(dict(assay=assay, kind=kind, k=k, conv=conv, r2=a, spearman=b, picks=picks))

    for i, k in enumerate(ks):
        for j, c in enumerate(NESTED_POOL):
            add("fixed", k, c, pred[i, j])
        p, picks = np.zeros(n), []
        for f, (_, _, te) in enumerate(splits):
            j = int(np.argmax(val[i, :, f]))
            p[te] = pred[i, j, te]
            picks.append(NESTED_POOL[j])
        add("fixed", k, "nested", p, ";".join(picks))
    for j, c in enumerate(NESTED_POOL):
        p, picks = np.zeros(n), []
        for f, (_, _, te) in enumerate(splits):
            i = int(np.argmax(val[:, j, f]))
            p[te] = pred[i, j, te]
            picks.append(str(ks[i]))
        add("nested_k", -1, c, p, ";".join(picks))
    p, picks = np.zeros(n), []
    for f, (_, _, te) in enumerate(splits):
        i, j = np.unravel_index(int(np.argmax(val[:, :, f])), val[:, :, f].shape)
        p[te] = pred[i, j, te]
        picks.append(f"{ks[i]}|{NESTED_POOL[j]}")
    add("nested_k", -1, "nested", p, ";".join(picks))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: compare the k = 64 and full-code arms with study13, and run "
                         "the permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae = load_sae_weights()
    if args.check is not None:
        worst = 0.0
        for assay in args.check:
            d = analyse(assay, o, sae, ks=[8, 64, FULL_K])
            old = pd.read_csv(o / "study13" / f"{assay}.csv")
            old = old[(old.scheme == "random") & (old.fold_seed == 11)]
            diffs = []
            for k, rep in ((64, "topk"), (FULL_K, "preact")):
                new = d[(d.kind == "fixed") & (d.k == k)].set_index("conv").r2
                ref = old[old.rep == rep].set_index("conv").r2
                for c in list(NESTED_POOL) + ["nested"]:
                    if rep == "preact" and c in ("z", "nested"):
                        continue                    # varies in the 7th digit with threads
                    diffs.append(abs(new[c] - ref[c]))
            worst = max(worst, max(diffs))
            p = analyse(assay, o, sae, permute=True, ks=[8, 64, FULL_K])
            p = p[p.conv.isin(("center", "nested"))]
            print(f"[check] {assay}: {len(diffs)} arms, max |R2 - study13| = {max(diffs):.2e}; "
                  f"permuted outcome, centring and selected: max R2 = {p.r2.max():+.3f}, "
                  f"median {p.r2.median():+.3f}", flush=True)
        print(f"[check] worst difference {worst:.2e}", flush=True)
        return
    dst = o / "study23"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = analyse(assay, o, sae)
        d.to_csv(dst / f"{assay}.csv", index=False)
        nk = d[(d.kind == "nested_k") & (d.conv == "nested")].iloc[0]
        print(f"[w{args.worker}] {assay} nested k and convention: R2 {nk.r2:+.3f} picks {nk.picks}",
              flush=True)


if __name__ == "__main__":
    main()
