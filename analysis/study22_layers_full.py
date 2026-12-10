#!/usr/bin/env python3
"""Blocks 20, 40 and 70 of ESMC-6B under every convention, with clipping, position-held-out
folds and a random projection.

study14_layers.py ran the four representations of each block under the nested pool only
(z-scoring, four floors, centring). The statements that clipping does not change the
released Top-k code, that the pre-Top-k code is equivalent to its input, and that a random
projection does slightly better than the pre-Top-k code were therefore block-60 results.
This script gives each block what study13_main.py gives block 60:

random folds, seed 11   dense input: the twelve conventions; pre-Top-k code and Top-k code:
                        the twelve plus clipping of rare or of common columns only;
                        per-token standardized input: nested pool; rectified random
                        projection of the standardized input: five draws, nested pool.
position-held-out folds dense, standardized, pre-Top-k, Top-k, random projection (first
                        draw): nested pool, with a validation block cut at a site boundary
                        (round3_common.strict_position_inner). These arms are also run
                        for block 60, with the site plus amino-acid baseline, so that all
                        four blocks share one position-held-out design.

With --check the nested-pool arms are compared with outputs/study14/{assay}.csv and every
arm is repeated with the outcome permuted.

Output: outputs/study22/{assay}.csv (layer, scheme, rep, conv, r2, spearman, edge, picks)
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from study6_conditioning import topk_matrix
from round3_common import STRICT, strict_position_inner
from scaleup_analyze import load_sae_weights
from study13_main import (CLIPS, FULL, K, NESTED_POOL, position_folds, random_folds, run,
                          site_aa_matrix)
from study14_layers import LAYERS, ROOT

HERE = Path(__file__).resolve().parent
DRAWS = 5


def analyse(assay, o, sae, layers=(20, 40, 60, 70), permute=False):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    lay = torch.load(o / "layer_stores" / f"{assay}.pt", weights_only=False)
    y = ref["y"].numpy().astype(np.float64)
    base = zlib.crc32(assay.encode())
    if permute:
        y = np.random.default_rng(base + 99).permutation(y)
    positions = np.asarray(ref["positions"])
    assign = {"random": random_folds(len(y), 5, 11), STRICT: position_folds(positions, 5)}
    strict = strict_position_inner(positions)
    rows = []

    def rec(L, rep, X, convs, scheme="random"):
        for r in run(X, y, assign[scheme], convs, scheme, inner=strict if scheme == STRICT else None):
            rows.append(dict(assay=assay, layer=L, scheme=scheme, rep=rep, **r))

    rec(0, "site_aa", site_aa_matrix(ref["keys"], positions), NESTED_POOL, STRICT)
    for L in layers:
        # Block 60: its random-fold arms are in study13; only the site-disjoint position
        # folds are added here, from the store and the SAE weights that study13 uses.
        only_position = L == 60
        E = (ref["dense"] if only_position else lay["dense"][L]).float().numpy()
        W, b = sae[L]
        if not only_position:
            rec(L, "dense", E, FULL)
        rec(L, "dense", E, NESTED_POOL, STRICT)
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        del E
        if not only_position:
            rec(L, "zscored", Z, NESTED_POOL)
        rec(L, "zscored", Z, NESTED_POOL, STRICT)
        # Block 60 draws its projection with the seed of study13 (base + s).
        for s in range(1 if only_position else DRAWS):
            G = np.random.default_rng(base + (0 if only_position else 1000 * L) + s).normal(
                scale=1.0 / np.sqrt(Z.shape[1]), size=W.shape).astype(np.float32)
            R = np.maximum((Z - b) @ G, 0.0).astype(np.float32)
            if not only_position:
                rec(L, "rand_proj" if s == 0 else f"rand_proj_s{s}", R, NESTED_POOL)
            if s == 0:
                rec(L, "rand_proj", R, NESTED_POOL, STRICT)
            del G, R
            gc.collect()
        P = np.maximum((Z - b) @ W, 0.0).astype(np.float32)
        del Z
        if not only_position:
            rec(L, "preact", P, FULL + CLIPS)
        rec(L, "preact", P, NESTED_POOL, STRICT)
        T = topk_matrix(P, K)
        del P
        if not only_position:
            rec(L, "topk", T, FULL + CLIPS)
        rec(L, "topk", T, NESTED_POOL, STRICT)
        del T
        gc.collect()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: reproduce study14 on these assays (block 40) and run the "
                         "permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae = {}
    for L in LAYERS:
        w = load_file(str(ROOT / f"models/sae6b/layer_{L}.safetensors"))
        sae[L] = (w["W_enc"].float().numpy(), w["b_dec"].float().numpy())
    sae[60] = load_sae_weights()
    if args.check is not None:
        worst = 0.0
        for assay in args.check:
            d = analyse(assay, o, sae, layers=(40,))
            old = pd.read_csv(o / "study14" / f"{assay}.csv")
            new = d[d.scheme == "random"]
            m = new.merge(old, on=["layer", "rep", "conv"], suffixes=("", "_old"))
            n_all = len(m)
            m = m[~((m.rep == "preact") & (m.conv == "z"))]    # varies in the 7th digit with threads
            diff = float((m.r2 - m.r2_old).abs().max())
            worst = max(worst, diff)
            p = analyse(assay, o, sae, layers=(40,), permute=True)
            p = p[p.conv.isin(("center", "nested"))]
            print(f"[check] {assay}: {len(m)} of {n_all} shared arms compared, "
                  f"max |R2 - study14| = {diff:.2e}; permuted outcome, centring and selected: "
                  f"max R2 = {p.r2.max():+.3f}, median {p.r2.median():+.3f}", flush=True)
        print(f"[check] worst difference {worst:.2e}", flush=True)
        return
    dst = o / "study22"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = analyse(assay, o, sae)
        d.to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
