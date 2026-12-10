#!/usr/bin/env python3
"""Clipping test for the Top-k SAEs with positions held out (E9 of outputs/prereg_round4.md).

The clipping test isolates the rare-latent mechanism: the probe is fitted on z-scored
features, and validation and test values are clipped to the range seen in fitting, for all
latents (zclip) or for rare latents only (zclip_rare). studies 13, 22 and 24 ran it under
random folds. With positions held out they ran the nested pool only, so no clipping arm
exists there. This script adds it for the released Top-k code and the pre-Top-k code of the
seven Top-k SAEs: ESMC-6B blocks 20, 40, 60, 70 and InterProt (ESM-2 650M) layers 16, 24, 32.

Folds, the site-disjoint validation block, penalty grid and fits are those of
study22_layers_full.py and study24_interprot.py (study13_main.run with
round3_common.strict_position_inner).

With --check the z arm is compared with the stored values of study22 and study24, and every
arm is repeated with the outcome permuted.

Output: outputs/study25/{assay}.csv (family, layer, scheme, rep, conv, r2, spearman, edge)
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

import study24_interprot as ip
from round3_common import STRICT, strict_position_inner
from scaleup_analyze import load_sae_weights
from study6_conditioning import topk_matrix
from study13_main import K, position_folds, run
from study14_layers import LAYERS, ROOT

HERE = Path(__file__).resolve().parent
CONVS = ("z", "zclip", "zclip_rare")
BLOCKS = (20, 40, 60, 70)


def analyse(assay, o, sae, isae, permute=False, blocks=BLOCKS, layers=ip.LAYERS):
    ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    y_all = ref["y"].numpy().astype(np.float64)
    pos_all = np.asarray(ref["positions"])
    seed = zlib.crc32(assay.encode()) + 99
    rows = []

    def rec(family, L, rep, X, y, positions):
        assign = position_folds(positions, 5)
        for r in run(X, y, assign, CONVS, STRICT, inner=strict_position_inner(positions)):
            rows.append(dict(assay=assay, family=family, layer=L, scheme=STRICT, rep=rep, **r))

    if blocks:
        y = np.random.default_rng(seed).permutation(y_all) if permute else y_all
        lay = torch.load(o / "layer_stores" / f"{assay}.pt", weights_only=False)
        for L in blocks:
            E = (ref["dense"] if L == 60 else lay["dense"][L]).float().numpy()
            W, b = sae[L]
            Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
            P = np.maximum((Z - b) @ W, 0.0).astype(np.float32)
            del E, Z
            rec("esmc", L, "preact", P, y, pos_all)
            T = topk_matrix(P, K)
            del P
            rec("esmc", L, "topk", T, y, pos_all)
            del T
            gc.collect()
        del lay
    for L in layers:
        st = torch.load(o / ip.STORE[L] / f"{assay}.pt", weights_only=False)
        keep = np.asarray(st["kept_rows"])
        y = y_all[keep]
        if permute:
            y = np.random.default_rng(seed).permutation(y)
        H = st["dense"][L].numpy().astype(np.float32)
        P, _, _ = ip.encode(H, isae[L])
        del H
        rec("interprot", L, "preact", P, y, pos_all[keep])
        T = topk_matrix(P, ip.K)
        del P
        rec("interprot", L, "topk", T, y, pos_all[keep])
        del T
        gc.collect()
    return pd.DataFrame(rows)


def stored(o, assay):
    """The z arms of the same design in studies 22 and 24."""
    a = pd.read_csv(o / "study22" / f"{assay}.csv")
    a = a[(a.scheme == STRICT) & a.rep.isin(("preact", "topk")) & (a.conv == "z")].assign(family="esmc")
    b = pd.concat([pd.read_csv(p) for p in sorted((o / "study24").glob(f"{assay}__l*.csv"))])
    b = b[(b.scheme == STRICT) & b.rep.isin(("preact", "topk")) & (b.conv == "z")].assign(family="interprot")
    return pd.concat([a, b])[["family", "layer", "rep", "r2"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--check", nargs="*", default=None, metavar="ASSAY",
                    help="pilot: reproduce the stored z arms and run the permuted-outcome control")
    args = ap.parse_args()
    o = args.out_dir
    sae = {}
    for L in LAYERS:
        w = load_file(str(ROOT / f"models/sae6b/layer_{L}.safetensors"))
        sae[L] = (w["W_enc"].float().numpy(), w["b_dec"].float().numpy())
    sae[60] = load_sae_weights()
    isae = {L: ip.load_sae(L) for L in ip.LAYERS}
    if args.check is not None:
        for assay in args.check:
            d = analyse(assay, o, sae, isae)
            m = d[d.conv == "z"].merge(stored(o, assay), on=["family", "layer", "rep"], suffixes=("", "_old"))
            assert len(m) == 14, len(m)
            for rep in ("topk", "preact"):
                g = m[m.rep == rep]
                dev = (g.r2 - g.r2_old).abs()
                rel = (dev / g.r2_old.abs().clip(lower=1.0)).max()
                print(f"[check] {assay} {rep}: z arm against studies 22 and 24, {len(g)} arms, "
                      f"largest |difference| {dev.max():.2e}, relative to max(1, |R2|) {rel:.2e}",
                      flush=True)
            p = analyse(assay, o, sae, isae, permute=True)
            p = p[p.conv.isin(("zclip", "zclip_rare"))]
            print(f"[check] {assay}: permuted outcome, clipped arms: max R2 = {p.r2.max():+.3f}, "
                  f"median {p.r2.median():+.3f}", flush=True)
        return
    dst = o / "study25"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in (names[::-1] if args.reverse else names):
        out = dst / f"{assay}.csv"
        if out.exists():
            continue
        d = analyse(assay, o, sae, isae)
        if not out.exists():
            d.to_csv(out, index=False)
        print(f"[w{args.worker}] {assay} rows={len(d)} done", flush=True)


if __name__ == "__main__":
    main()
