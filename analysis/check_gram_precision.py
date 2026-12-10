#!/usr/bin/env python3
"""Does the R2 of the pre-Top-k code depend on the thread count or on the Gram-matrix precision?

study13_main.py accumulates the Gram matrix of the scaled fitting matrix in float32 and
solves in float64. This script refits the pre-Top-k code of the named assays under
z-scoring and centring with a given number of threads, and with the Gram matrix formed in
float32 (as in the analysis) or in float64.

Usage: check_gram_precision.py <threads> <32|64> <assay> [<assay> ...]
Output of the four combinations for two assays: outputs/gram_precision_check.txt
"""
import sys, os
nthreads = sys.argv[1]; gram64 = sys.argv[2] == "64"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = nthreads

import numpy as np, torch
import study13_main as m
from scaleup_analyze import load_sae_weights
from pathlib import Path
O = Path(m.__file__).resolve().parent / "outputs"
W_enc, b_dec = load_sae_weights()
if gram64:
    src = open(m.__file__).read()
    assert "M = (A @ A.T if dual else A.T @ A).astype(np.float64)" in src
    src = src.replace("M = (A @ A.T if dual else A.T @ A).astype(np.float64)",
                      "A6 = A.astype(np.float64); M = (A6 @ A6.T if dual else A6.T @ A6)")
    ns = {"__name__": "study13_patched", "__file__": m.__file__}
    exec(compile(src, m.__file__, "exec"), ns)
    fold_fit, inner_split, random_folds, r2 = ns["fold_fit"], ns["inner_split"], ns["random_folds"], ns["r2"]
else:
    fold_fit, inner_split, random_folds = m.fold_fit, m.inner_split, m.random_folds
    from study6_conditioning import r2
for assay in sys.argv[3:]:
    d = torch.load(O / "scaleup_stores" / f"{assay}.pt", weights_only=False)
    E = d["dense"].float().numpy(); y = d["y"].numpy().astype(np.float64); n = len(y)
    Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
    P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
    assign = random_folds(n, 5, 11)
    out = {}
    for conv in ("z", "center"):
        pred = np.zeros(n)
        for f in range(5):
            te = np.flatnonzero(assign == f)
            tr, va = inner_split(np.flatnonzero(assign != f), f, "random")
            _, pred[te], _, _ = fold_fit(P, y, tr, va, te, conv, n)
        out[conv] = r2(y, pred)
    print(f"threads={nthreads} gram={'64' if gram64 else '32'} {assay} z={out['z']:.10f} center={out['center']:.10f}", flush=True)
