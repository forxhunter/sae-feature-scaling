#!/usr/bin/env python3
"""The InterPLM L1 SAEs on ESM-2 650M under the main protocol of study13.

InterPLM releases ReLU SAEs trained with an L1 penalty (10,240 latents) for several layers of
ESM-2 650M. Their default weights (ae_normalized.pt) rescale each latent so that its maximum
activation on Swiss-Prot is 1. The released code is f(h) = ReLU(W_enc (h - b) + b_enc); it has
no hard sparsity cut, so the comparison practitioners make, released code against dense input,
involves every rarely active latent.

Representations per layer (18, 24, 30): the dense activation h (1,280), the released code f(h)
(10,240), a Top-64 cut of f(h), and a rectified Gaussian random projection of h - b with the
same shape (entries with variance 1/1280; seed crc32(assay) + layer). Conventions: the twelve of
study13 plus clipping restricted to rare or common columns for f(h). Folds, validation split,
penalty grid and metrics are those of study13 (random folds, seed 11).

Output: outputs/study15/{assay}.csv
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

from study6_conditioning import diagnostics, topk_matrix
from study13_main import CLIPS, FULL, random_folds, run

HERE = Path(__file__).resolve().parent
LAYERS = (18, 24, 30)
REPO = "Elana/InterPLM-esm2-650m"


def load_sae(L):
    sd = torch.load(hf_hub_download(REPO, f"layer_{L}/ae_normalized.pt"), map_location="cpu",
                    weights_only=False)
    return (sd["encoder.weight"].float().numpy().T, sd["encoder.bias"].float().numpy(),
            sd["bias"].float().numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    o = args.out_dir
    sae = {L: load_sae(L) for L in LAYERS}
    dst = o / "study15"
    dst.mkdir(exist_ok=True)
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists() or not (o / "esm2_stores" / f"{assay}.pt").exists():
            continue
        ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        st = torch.load(o / "esm2_stores" / f"{assay}.pt", weights_only=False)
        keep = np.asarray(st["kept_rows"])
        y = ref["y"].numpy().astype(np.float64)[keep]
        assign = random_folds(len(y), 5, 11)
        rows = []
        for L in LAYERS:
            H = st["dense"][L].numpy().astype(np.float32)
            W, be, b = sae[L]
            Fc = np.maximum((H - b) @ W + be, 0.0).astype(np.float32)
            G = np.random.default_rng(zlib.crc32(assay.encode()) + L).normal(
                scale=1.0 / np.sqrt(H.shape[1]), size=W.shape).astype(np.float32)
            R = np.maximum((H - b) @ G, 0.0).astype(np.float32)
            for rep, X, convs in (("dense", H, FULL), ("sae", Fc, FULL + CLIPS),
                                  ("sae_topk", topk_matrix(Fc, 64), FULL),
                                  ("rand_proj", R, FULL)):
                dg = diagnostics(X, len(y)) if rep != "dense" else {}
                for r in run(X, y, assign, convs, "random"):
                    rows.append(dict(assay=assay, layer=L, rep=rep, **r,
                                     **{f"d_{k}": v for k, v in dg.items()}))
            del H, Fc, G, R
            gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} n={len(y)} done", flush=True)


if __name__ == "__main__":
    main()
