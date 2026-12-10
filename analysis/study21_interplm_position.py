#!/usr/bin/env python3
"""The InterPLM L1 SAEs with positions held out, and under two further fold permutations.

study15_interplm.py compares the released L1 code with the dense input of ESM-2 650M on
random folds with one permutation (seed 11). Folds that hold out whole
positions are a stricter design; it was run for the block-60 SAE of ESMC-6B only. This script applies
it to the three InterPLM layers with the functions of study13_main.py, so the two are
comparable:

position  five contiguous blocks of sites (position_folds); the inner validation set is
          the block of later sites of each training split, cut at a site boundary
          (round3_common.strict_position_inner; scheme "position_strict" in the output).
          Representations: one-hot site plus substituted amino acid, dense input, released
          code, rectified random projection. Conventions: the nested pool, and for the
          dense input and the released code also clipping of validation and test values
          (all columns, and rare columns only for the released code).
random    permutations 12 and 13 for the dense input and the released code, nested pool.

With --check the seed-11 random arms are refitted as well and compared with
outputs/study15/{assay}.csv, and every arm is repeated with the outcome permuted.

Output: outputs/study21/{assay}.csv (layer, scheme, fold_seed, rep, conv, r2, spearman, ...)
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from round3_common import STRICT, strict_position_inner
from study13_main import NESTED_POOL, position_folds, random_folds, run, site_aa_matrix
from study15_interplm import LAYERS, load_sae

HERE = Path(__file__).resolve().parent


def codes(H, sae, assay, L):
    """Released code and rectified random projection of the same shape (as in study15)."""
    W, be, b = sae
    Fc = np.maximum((H - b) @ W + be, 0.0).astype(np.float32)
    G = np.random.default_rng(zlib.crc32(assay.encode()) + L).normal(
        scale=1.0 / np.sqrt(H.shape[1]), size=W.shape).astype(np.float32)
    R = np.maximum((H - b) @ G, 0.0).astype(np.float32)
    return Fc, R


def analyse(assay, o, sae, check=False, permute=False):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    st = torch.load(o / "esm2_stores" / f"{assay}.pt", weights_only=False)
    keep = np.asarray(st["kept_rows"])
    y = ref["y"].numpy().astype(np.float64)[keep]
    if permute:
        y = np.random.default_rng(zlib.crc32(assay.encode()) + 99).permutation(y)
    positions = np.asarray(ref["positions"])[keep]
    keys = list(np.asarray(ref["keys"])[keep])          # kept_rows is a boolean mask
    posf = position_folds(positions, 5)
    strict = strict_position_inner(positions)
    F = {s: random_folds(len(y), 5, s) for s in (11, 12, 13)}
    rows = []

    def rec(L, rep, X, convs, scheme, seed):
        assign = posf if scheme == STRICT else F[seed]
        for r in run(X, y, assign, convs, scheme, inner=strict if scheme == STRICT else None):
            rows.append(dict(assay=assay, layer=L, scheme=scheme, fold_seed=seed, rep=rep, **r))

    rec(0, "site_aa", site_aa_matrix(keys, positions), NESTED_POOL, STRICT, 0)
    for L in LAYERS:
        H = st["dense"][L].numpy().astype(np.float32)
        Fc, R = codes(H, sae[L], assay, L)
        rec(L, "dense", H, NESTED_POOL + ("zclip",), STRICT, 0)
        rec(L, "sae", Fc, NESTED_POOL + ("zclip", "zclip_rare"), STRICT, 0)
        rec(L, "rand_proj", R, NESTED_POOL, STRICT, 0)
        for s in ((11, 12, 13) if check else (12, 13)):
            rec(L, "dense", H, NESTED_POOL, "random", s)
            rec(L, "sae", Fc, NESTED_POOL, "random", s)
        del H, Fc, R
        gc.collect()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: reproduce study15 on these assays and run the permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae = {L: load_sae(L) for L in LAYERS}
    if args.check is not None:
        worst = 0.0
        for assay in args.check:
            d = analyse(assay, o, sae, check=True)
            old = pd.read_csv(o / "study15" / f"{assay}.csv")
            new = d[(d.scheme == "random") & (d.fold_seed == 11)]
            m = new.merge(old, on=["layer", "rep", "conv"], suffixes=("", "_old"))
            m = m[~((m.rep == "sae") & (m.conv == "z"))]       # varies in the 7th digit with threads
            diff = float((m.r2 - m.r2_old).abs().max())
            worst = max(worst, diff)
            p = analyse(assay, o, sae, permute=True)
            p = p[p.conv.isin(("center", "nested"))]
            print(f"[check] {assay}: {len(m)} seed-11 arms, max |R2 - study15| = {diff:.2e}; "
                  f"permuted outcome, centring and selected: max R2 = {p.r2.max():+.3f}, "
                  f"median {p.r2.median():+.3f}", flush=True)
        print(f"[check] worst difference {worst:.2e}", flush=True)
        return
    dst = o / "study21"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists() or not (o / "esm2_stores" / f"{assay}.pt").exists():
            continue
        d = analyse(assay, o, sae)
        d.to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
