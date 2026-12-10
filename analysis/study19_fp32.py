#!/usr/bin/env python3
"""Precision check: the block-60 analysis repeated on float32 activations.

Two questions from review.

1. Are the rarely active latents of the pre-Top-k code produced by float16 rounding of the
   model activations? For each assay the code is computed twice, from the float16 store
   used everywhere else and from a float32 forward pass (extract_fp32_l60.py), and the
   live and rare latents, their supports and their values are compared.
2. Do the step costs change? The probes of study13_main.py (same folds, same penalty
   grid, same conventions) are fitted to the dense input, the pre-Top-k code and the
   Top-k code from both precisions.

The float16 arm is refitted here, not read back, so both arms go through the same code.
Its R^2 is then compared with outputs/study13/{assay}.csv as a check that this script
reproduces the main analysis.

Output: outputs/study19/{assay}.csv (long: precision, rep, conv, r2, spearman)
        outputs/study19/{assay}_diag.csv (one row of diagnostics)
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaleup_analyze import load_sae_weights
from study6_conditioning import topk_matrix
from study13_main import K, NESTED_POOL, random_folds, run

HERE = Path(__file__).resolve().parent


def encode(E, W_enc, b_dec, dtype):
    """Pre-Top-k code from dense activations E, computed in the given dtype."""
    E = E.astype(dtype)
    Z = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)
    return np.maximum((Z - b_dec.astype(dtype)) @ W_enc.astype(dtype), 0.0)


def support_stats(P, n):
    cnt = (P > 0).sum(0)
    live = cnt > 0
    rare = live & (cnt < 0.01 * n)
    sd = P[:, live].std(0)
    return cnt, live, rare, float(sd.min())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--assays", nargs="*", default=None)
    ap.add_argument("--layer", type=int, default=60, choices=(20, 40, 60, 70),
                    help="block; 60 is the main analysis, the others use the per-block SAE of "
                         "study14 and the stores of extract_layers.py and extract_fp32_layers.py")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    args = ap.parse_args()
    L = args.layer
    if L == 60:
        W_enc, b_dec = load_sae_weights()
        dst, src32 = args.out_dir / "study19", args.out_dir / "fp32_stores"
    else:
        from safetensors.torch import load_file
        w = load_file(str(Path("/mnt/storage/2026_Multi") / f"models/sae6b/layer_{L}.safetensors"))
        W_enc, b_dec = w["W_enc"].float().numpy(), w["b_dec"].float().numpy()
        dst, src32 = args.out_dir / f"study19_l{L}", args.out_dir / "fp32_layer_stores"
    dst.mkdir(exist_ok=True)
    names = args.assays or sorted(p.stem for p in src32.glob("*.pt"))
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d16 = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        d32 = torch.load(src32 / f"{assay}.pt", weights_only=False)
        if d16["keys"] != d32["keys"]:
            raise RuntimeError(f"{assay}: keys differ between the two stores")
        y = d16["y"].numpy().astype(np.float64)
        n = len(y)
        if L == 60:
            E16 = d16["dense"].float().numpy()
            E32 = d32["dense32"].numpy()
        else:
            lay = torch.load(args.out_dir / "layer_stores" / f"{assay}.pt", weights_only=False)
            if lay["keys"] != d16["keys"]:
                raise RuntimeError(f"{assay}: keys differ between the float16 stores")
            E16 = lay["dense"][L].float().numpy()
            E32 = d32["dense32"][L].numpy()
            del lay
        # The main analysis encodes the float16 store in float32. The float32 activations
        # are encoded in float64, so that this arm has no rounding the first one lacks.
        P16 = encode(E16, W_enc, b_dec, np.float32).astype(np.float32)
        P32 = encode(E32, W_enc, b_dec, np.float64).astype(np.float32)

        c16, live16, rare16, minsd16 = support_stats(P16, n)
        c32, live32, rare32, minsd32 = support_stats(P32, n)
        same_support = ((P16 > 0) == (P32 > 0)).all(0)
        nz16, nz32 = P16[:, rare16], P32[:, rare16]
        both = (nz16 > 0) & (nz32 > 0)
        relerr = np.abs(nz16[both] - nz32[both]) / nz32[both]
        med_all = float(np.median(P32[P32 > 0]))
        rare_vals = P32[:, rare32]
        rare_vals = rare_vals[rare_vals > 0]
        # largest activation of each rare latent, relative to the median nonzero activation
        rare_max = P32[:, rare32].max(0)
        T16, T32 = topk_matrix(P16, K), topk_matrix(P32, K)
        overlap = ((T16 > 0) & (T32 > 0)).sum(1) / K
        diag = dict(
            assay=assay, n=n,
            dense_rel_diff_median=float(np.median(
                np.linalg.norm(E16 - E32, axis=1) / np.linalg.norm(E32, axis=1))),
            live16=int(live16.sum()), live32=int(live32.sum()),
            rare16=int(rare16.sum()), rare32=int(rare32.sum()),
            min_sd16=minsd16, min_sd32=minsd32,
            rare16_same_support=float(same_support[rare16].mean()),
            rare16_still_live=float(live32[rare16].mean()),
            rare16_still_rare=float(rare32[rare16].mean()),
            rare32_also_rare16=float(rare16[rare32].mean()),
            rare_value_relerr_median=float(np.median(relerr)) if relerr.size else np.nan,
            median_nonzero_all=med_all,
            median_nonzero_rare=float(np.median(rare_vals)),
            rare_max_over_median_all=float(np.median(rare_max) / med_all),
            rare_max_below_0p001_median=float((rare_max < 1e-3 * med_all).mean()),
            rare_max_below_0p01_median=float((rare_max < 1e-2 * med_all).mean()),
            rare_single_row=float((c32[rare32] == 1).mean()),
            topk_overlap_mean=float(overlap.mean()),
            topk_identical_rows=float((overlap == 1).mean()),
        )

        assign = random_folds(n, 5, 11)
        rows = []
        for prec, E, P, T in (("float16", E16, P16, T16), ("float32", E32, P32, T32)):
            for rep, X in (("dense", E.astype(np.float32)), ("preact", P), ("topk", T)):
                for r in run(X, y, assign, NESTED_POOL, "random"):
                    rows.append(dict(assay=assay, precision=prec, rep=rep, conv=r["conv"],
                                     r2=r["r2"], spearman=r["spearman"]))
            gc.collect()
        out = pd.DataFrame(rows)

        # Reference for the float16 arm: study13 for block 60, study14 for the other blocks.
        # The two diagnostic columns keep the name study13_dev_* for every block.
        if L == 60:
            ref = pd.read_csv(args.out_dir / "study13" / f"{assay}.csv")
            ref = ref[(ref.scheme == "random") & (ref.fold_seed == 11)]
        else:
            ref = pd.read_csv(args.out_dir / "study14" / f"{assay}.csv")
            ref = ref[ref.layer == L]
        ref = ref.set_index(["rep", "conv"]).r2
        mine = out[out.precision == "float16"].set_index(["rep", "conv"]).r2
        # Not bit-identical: the Gram matrices are float32 and the thread count differs
        # between runs. The deviation is written out and summarized, not hidden.
        dev = (mine - ref.reindex(mine.index)).abs()
        worst = float(dev.max())
        if not np.isfinite(worst):
            raise RuntimeError(f"{assay}: the reference lacks a row this script refits")
        diag["study13_dev_max"] = worst
        diag["study13_dev_max_bounded"] = float(dev[dev.index.get_level_values("conv") != "z"].max())
        pd.DataFrame([diag]).to_csv(dst / f"{assay}_diag.csv", index=False)
        out.to_csv(dst / f"{assay}.csv", index=False)
        print(f"{assay} n={n} rare {diag['rare16']}/{diag['rare32']} "
              f"same support {diag['rare16_same_support']:.3f} "
              f"reproduces the stored float16 results to {worst:.1e} "
              f"(bounded conventions {diag['study13_dev_max_bounded']:.1e})", flush=True)
        del P16, P32, T16, T32, E16, E32
        gc.collect()


if __name__ == "__main__":
    main()
