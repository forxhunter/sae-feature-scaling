#!/usr/bin/env python3
"""A second Top-k release: the InterProt SAEs on ESM-2 650M, under the protocol of study13.

InterProt (github.com/etowahadams/interprot, weights at huggingface.co/liambai/InterProt-ESM2-SAEs)
releases Top-k SAEs with 4,096 latents for several layers of ESM-2 650M. The forward pass
below is taken from interprot/sae_model.py of that repository (SparseAutoencoder.get_acts):

    x   = (h - mean(h)) / (std(h) + 1e-5)        per token, unbiased standard deviation
    pre = (x - b_pre) @ w_enc + b_enc
    a   = ReLU of the k largest entries of pre, all other entries zero

k is not stored in the checkpoints. The usage code of the release constructs the model
with its default, k = 128, and that value is used here. ReLU after the selection equals a
selection among the rectified values, so the pre-Top-k code is ReLU(pre), as for ESMC-6B.

Layers: 24 from outputs/esm2_stores, 16 and 32 from outputs/esm2_stores_interprot (float32,
extract_esm2.py --layers 16 32). hidden_states[L] of the Hugging Face model is used, as in
the usage code of the release.

--verify prints, for a few assays, the number of nonzero latents per token and the share
of the variance of the activations that the reconstruction explains, for several k.

Representations: dense input, pre-Top-k code, released Top-k code. Random folds (seed 11):
the twelve conventions, plus clipping of rare or common columns for the two codes.
Position-held-out folds with a site-disjoint validation block: nested pool.

Output: outputs/study24/{assay}__l{layers}.csv, one file per assay and set of layers
"""
from __future__ import annotations

import argparse
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from round3_common import STRICT, strict_position_inner
from study6_conditioning import diagnostics, topk_matrix
from study13_main import CLIPS, FULL, NESTED_POOL, position_folds, random_folds, run

HERE = Path(__file__).resolve().parent
REPO = "liambai/InterProt-ESM2-SAEs"
LAYERS = (16, 24, 32)
STORE = {16: "esm2_stores_interprot", 24: "esm2_stores", 32: "esm2_stores_interprot"}
K = 128
KEYS = {"w_enc", "w_dec", "b_enc", "b_pre"}


def load_sae(L):
    sd = load_file(hf_hub_download(REPO, f"esm2_plm1280_l{L}_sae4096.safetensors"))
    if not KEYS <= set(sd):
        raise RuntimeError(f"layer {L}: checkpoint keys {sorted(sd)} lack {sorted(KEYS - set(sd))}")
    w = {k: sd[k].float().numpy() for k in KEYS}
    if w["w_enc"].shape != (1280, 4096) or w["w_dec"].shape != (4096, 1280):
        raise RuntimeError(f"layer {L}: unexpected shapes {w['w_enc'].shape} {w['w_dec'].shape}")
    return w


def encode(H, w):
    """Pre-Top-k code ReLU(pre), with the per-token mean and standard deviation of LN."""
    H = H.astype(np.float64)
    mu = H.mean(axis=1, keepdims=True)
    sd = H.std(axis=1, ddof=1, keepdims=True)
    x = ((H - mu) / (sd + 1e-5)).astype(np.float32)
    pre = (x - w["b_pre"]) @ w["w_enc"] + w["b_enc"]
    return np.maximum(pre, 0.0).astype(np.float32), mu, sd


def explained(H, P, mu, sd, w, k):
    T = topk_matrix(P, k) if k < P.shape[1] else P
    rec = (T @ w["w_dec"] + w["b_pre"]).astype(np.float64) * sd + mu
    res = ((H - rec) ** 2).sum()
    return 1.0 - res / ((H - H.mean(axis=0)) ** 2).sum(), 1.0 - res / ((H - mu) ** 2).sum()


def analyse(assay, o, sae, permute=False, layers=LAYERS):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    y_all = ref["y"].numpy().astype(np.float64)
    rows = []
    for L in layers:
        st = torch.load(o / STORE[L] / f"{assay}.pt", weights_only=False)
        keep = np.asarray(st["kept_rows"])
        y = y_all[keep]
        if permute:
            y = np.random.default_rng(zlib.crc32(assay.encode()) + 99).permutation(y)
        positions = np.asarray(ref["positions"])[keep]
        assign = {"random": random_folds(len(y), 5, 11), STRICT: position_folds(positions, 5)}
        strict = strict_position_inner(positions)
        H = st["dense"][L].numpy().astype(np.float32)
        P, _, _ = encode(H, sae[L])
        T = topk_matrix(P, K)
        for rep, X, convs in (("dense", H, FULL), ("preact", P, FULL + CLIPS), ("topk", T, FULL + CLIPS)):
            dg = diagnostics(X, len(y)) if rep != "dense" else {}
            for scheme, cv in (("random", convs), (STRICT, NESTED_POOL)):
                for r in run(X, y, assign[scheme], cv, scheme, inner=strict if scheme == STRICT else None):
                    rows.append(dict(assay=assay, layer=L, scheme=scheme, rep=rep, **r,
                                     **{f"d_{k}": v for k, v in dg.items()}))
        del H, P, T
        gc.collect()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    ap.add_argument("--verify", nargs="*", default=None, metavar="ASSAY",
                    help="acceptance test of the forward pass on these assays")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="permuted-outcome control on these assays")
    args = ap.parse_args()
    o = args.out_dir
    layers = tuple(args.layers)
    sae = {L: load_sae(L) for L in layers}
    if args.verify is not None:
        for assay in args.verify:
            for L in layers:
                st = torch.load(o / STORE[L] / f"{assay}.pt", weights_only=False)
                H = st["dense"][L].numpy().astype(np.float64)
                P, mu, sd = encode(H, sae[L])
                nz = (topk_matrix(P, K) > 0).sum(axis=1)
                ev = {k: explained(H, P, mu, sd, sae[L], k) for k in (32, 64, 128, 256, 4096)}
                print(f"[verify] {assay} layer {L}: n={len(H)}; positive pre-activations per token "
                      f"median {int(np.median((P > 0).sum(axis=1)))}; nonzero latents at k={K}: "
                      f"median {int(np.median(nz))}, min {int(nz.min())}, max {int(nz.max())}; "
                      "variance explained (around column means | around token means) "
                      + " ".join(f"k={k}: {a:.3f}|{b:.3f}" for k, (a, b) in ev.items()), flush=True)
        return
    if args.check is not None:
        for assay in args.check:
            p = analyse(assay, o, sae, permute=True, layers=layers)
            p = p[p.conv.isin(("center", "nested"))]
            print(f"[check] {assay}: permuted outcome, centring and selected: max R2 = "
                  f"{p.r2.max():+.3f}, median {p.r2.median():+.3f}", flush=True)
        return
    dst = o / "study24"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        out = dst / f"{assay}__l{'-'.join(map(str, layers))}.csv"
        if out.exists():
            continue
        d = analyse(assay, o, sae, layers=layers)
        d.to_csv(out, index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
