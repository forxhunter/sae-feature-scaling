#!/usr/bin/env python3
"""Main analysis of the revised manuscript: every representation under every scaling
convention, with a random inner validation split, a wide penalty grid, R^2 and Spearman.

Changes from study10, each prompted by review:

* The inner validation set is a seeded random 15% of each outer training split. study10's
  default used the last 15% in store order, which is a block of later sites while the test
  folds are random (see validation_overlap.py); that design is kept only for the
  position-held-out folds, where validation and test are then both new sites.
* One penalty grid for every fit, 10^-4 ... 10^9 (14 values), and the chosen penalty is
  recorded so that grid-edge selections can be counted.
* Held-out Spearman correlation is reported beside R^2, both on pooled out-of-fold
  predictions.
* A representation-free baseline: one-hot site plus one-hot substituted amino acid.
* Two more conventions used for sparse inputs: max-abs scaling (d_j = max |x_j - mu_j| on
  the fitting rows) and binarized latents (x > 0, then z-scored).
* The random projection is drawn five times (seeds crc32(assay) + s, s = 0..4).
* The outer folds are drawn with three permutation seeds (11, 12, 13) for the main arms.

Output: outputs/study13/{assay}.csv, long format
        (scheme, fold_seed, rep, conv, r2, spearman, edge, picks)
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
from study3_topk_specific import build_arm, pca_reduce
from study6_conditioning import r2, topk_matrix

HERE = Path(__file__).resolve().parent
K = 64
GRID = [10.0 ** e for e in range(-4, 10)]
FLOORS = (0.10, 0.25, 0.50, 0.75)
NESTED_POOL = ("z",) + tuple(f"floor{q:.2f}" for q in FLOORS) + ("center",)
FULL = ("z", "zclip") + tuple(f"floor{q:.2f}" for q in FLOORS) + (
    "center", "sup1", "sup5", "maxabs", "binary")
CLIPS = ("zclip_rare", "zclip_common")
# Further clipping arms: name -> function of the live fitting columns that returns the
# boolean mask of the columns to clip (filled by study27_magnitude.py; empty otherwise).
CLIP_MASKS: dict = {}
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384]


def random_folds(n, folds, seed):
    return np.random.default_rng(seed).permutation(n) % folds


def position_folds(positions, folds):
    pos = np.asarray(positions)
    uniq, counts = np.unique(pos, return_counts=True)
    edges = np.searchsorted(np.cumsum(counts), np.linspace(0, counts.sum(), folds + 1)[1:-1])
    block = np.zeros(len(uniq), dtype=int)
    for e in edges:
        block[e + 1:] += 1
    return block[np.searchsorted(uniq, pos)]


def inner_split(rest, f, scheme):
    cut = max(2, int(0.85 * len(rest)))
    if scheme == "position":
        return rest[:cut], rest[cut:]          # a block of later sites: new sites, as in test
    perm = np.random.default_rng(2000 + f).permutation(len(rest))
    return np.sort(rest[perm[:cut]]), np.sort(rest[perm[cut:]])


def fold_fit(X, y, tr, va, te, conv, n_all):
    """Best-on-validation ridge for one convention: (val R2, test predictions, penalty index)."""
    if conv == "binary":
        X = (X > 0).astype(np.float32)
        conv = "z"
    diag = None
    Xtr = X[tr]
    sd = Xtr.std(axis=0)
    live = sd > 0
    if conv.startswith("sup"):
        live &= (Xtr > 0).sum(axis=0) >= int(np.ceil(float(conv[3:]) / 100 * n_all))
    if live.sum() < 2:
        return -np.inf, np.full(len(te), float(y[tr].mean())), -1, None
    mu = Xtr[:, live].mean(axis=0)
    s = sd[live]
    if conv.startswith("floor"):
        s = np.maximum(s, np.quantile(s, float(conv[5:])))
    elif conv == "center":
        s = np.ones_like(s)
    elif conv == "maxabs":
        s = np.abs(Xtr[:, live] - mu).max(axis=0)
    S = ((X[:, live] - mu) / s).astype(np.float32)
    if conv in ("zclip", "zclip_rare", "zclip_common") or conv in CLIP_MASKS:
        lo, hi = S[tr].min(axis=0), S[tr].max(axis=0)
        cols = np.ones(S.shape[1], bool)
        if conv in CLIP_MASKS:
            cols = CLIP_MASKS[conv](Xtr[:, live])
        elif conv != "zclip":
            rare = (Xtr[:, live] > 0).sum(axis=0) < 0.01 * len(tr)
            cols = rare if conv == "zclip_rare" else ~rare
        S[np.ix_(va, cols)] = np.clip(S[np.ix_(va, cols)], lo[cols], hi[cols])
        S[np.ix_(te, cols)] = np.clip(S[np.ix_(te, cols)], lo[cols], hi[cols])
    if conv == "z":
        m = np.abs(S[te]).max(axis=1)
        diag = (float(m.max()), float((m > 100).mean()))
    A = S[tr]
    c = float(y[tr].mean())
    dual = A.shape[1] > A.shape[0]
    M = (A @ A.T if dual else A.T @ A).astype(np.float64)
    ev, U = np.linalg.eigh((M + M.T) / 2.0)
    ev = np.clip(ev, 0.0, None)
    yc = y[tr] - c
    A64 = A.astype(np.float64)
    proj = U.T @ yc if dual else U.T @ (A64.T @ yc)
    best = None
    for i, a in enumerate(GRID):
        if dual:
            w = A64.T @ (U @ (proj / (ev + a)))
        else:
            w = U @ (proj / (ev + a))
        sc = r2(y[va], S[va].astype(np.float64) @ w + c)
        if best is None or sc > best[0]:
            best = (sc, w, i)
    return best[0], S[te].astype(np.float64) @ best[1] + c, best[2], diag


def run(X, y, assign, convs, scheme, inner=None):
    """inner, if given, replaces inner_split (same signature); see round3_common.py."""
    n = len(y)
    nested = set(NESTED_POOL) <= set(convs)
    pred = {c: np.zeros(n) for c in convs}
    edge = {c: 0 for c in convs}
    diags = []
    if nested:
        pred["nested"] = np.zeros(n)
        edge["nested"] = 0
        picks = []
    folds = int(assign.max()) + 1
    for f in range(folds):
        te = np.flatnonzero(assign == f)
        tr, va = (inner or inner_split)(np.flatnonzero(assign != f), f, scheme)
        val, idx = {}, {}
        for c in convs:
            val[c], pred[c][te], idx[c], dg = fold_fit(X, y, tr, va, te, c, n)
            if dg is not None:
                diags.append(dg)
            edge[c] += idx[c] in (0, len(GRID) - 1)
        if nested:
            pick = max(NESTED_POOL, key=lambda c: val[c])
            pred["nested"][te] = pred[pick][te]
            edge["nested"] += idx[pick] in (0, len(GRID) - 1)
            picks.append(pick)
        gc.collect()
    out = []
    for c, p in pred.items():
        rho = stats.spearmanr(y, p).statistic if np.std(p) > 0 else np.nan
        row = dict(conv=c, r2=r2(y, p), spearman=rho, edge=edge[c] / folds,
                   picks=";".join(picks) if (c == "nested") else "")
        if c == "z" and diags:
            row["max_test_z"] = max(d[0] for d in diags)
            row["frac_test_over100"] = float(np.mean([d[1] for d in diags]))
        out.append(row)
    return out


def site_aa_matrix(keys, positions):
    pos = np.asarray(positions)
    aa = np.array([k[-1] for k in keys])
    S = (pos[:, None] == np.unique(pos)[None, :]).astype(np.float32)
    A = (aa[:, None] == np.unique(aa)[None, :]).astype(np.float32)
    return np.hstack([S, A])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--assays", nargs="*", default=None)
    args = ap.parse_args()
    W_enc, b_dec = load_sae_weights()
    dst = args.out_dir / "study13"
    dst.mkdir(exist_ok=True)
    names = args.assays or sorted(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        E = d["dense"].float().numpy()
        y = d["y"].numpy().astype(np.float64)
        n = len(y)
        rows = []
        F = {s: random_folds(n, 5, s) for s in (11, 12, 13)}
        posf = position_folds(d["positions"], 5)

        def rec(rep, X, convs, scheme="random", seed=11):
            assign = posf if scheme == "position" else F[seed]
            for r in run(X, y, assign, convs, scheme):
                rows.append(dict(assay=assay, scheme=scheme, fold_seed=seed, rep=rep, **r))

        main3 = ("z", "floor0.25", "center")
        rec("site_aa", site_aa_matrix(d["keys"], d["positions"]), FULL[:-1])
        rec("site_aa", site_aa_matrix(d["keys"], d["positions"]), NESTED_POOL, "position")
        rec("dense", E, FULL)
        rec("dense", E, NESTED_POOL, "position")
        for s in (12, 13):
            rec("dense", E, NESTED_POOL, seed=s)
        Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        E16 = E.astype(np.float64)
        del E
        rec("zscored", Z, FULL)
        rec("zscored", Z, NESTED_POOL, "position")
        base = zlib.crc32(assay.encode())
        for s in range(5):
            G = np.random.default_rng(base + s).normal(
                scale=1.0 / np.sqrt(Z.shape[1]), size=W_enc.shape).astype(np.float32)
            R = np.maximum((Z - b_dec) @ G, 0.0).astype(np.float32)
            if s == 0:
                Rn = np.maximum(Z @ G, 0.0).astype(np.float32)
                rec("rand_proj_nobias", Rn, NESTED_POOL)
                del Rn
                rec("rand_proj", R, FULL)
                rec("rand_proj", R, NESTED_POOL, "position")
                rec("rand_proj_topk", topk_matrix(R, K), main3)
            else:
                rec(f"rand_proj_s{s}", R, NESTED_POOL)
            del R, G
            gc.collect()
        P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Z
        gc.collect()
        rec("preact", P, FULL + CLIPS)
        rec("preact", P, NESTED_POOL, "position")
        # Precision: activations are stored in float16. Perturb the dense input by one
        # float16 rounding step (relative 2^-11, random sign) and recompute the code.
        rng = np.random.default_rng(base)
        Eq = E16 * (1 + rng.choice([-1.0, 1.0], size=E16.shape) * 2.0 ** -11)
        Zq = ((Eq - Eq.mean(1, keepdims=True)) / (Eq.std(1, keepdims=True) + 1e-5)).astype(np.float32)
        Pq = np.maximum((Zq - b_dec) @ W_enc, 0.0).astype(np.float32)
        del Eq, Zq
        live_p, live_q = (P > 0).sum(0), (Pq > 0).sum(0)
        rare_p = (live_p > 0) & (live_p < 0.01 * n)
        rows.append(dict(assay=assay, scheme="diag", fold_seed=0, rep="precision", conv="rare_overlap",
                         r2=float((rare_p & (live_q == live_p)).sum() / max(rare_p.sum(), 1)),
                         spearman=np.nan, edge=np.nan, picks=""))
        rec("preact_perturbed", Pq, ("z", "floor0.25"))
        del Pq
        thr = 1e-3 * float(np.median(P[P > 0]))
        rec("preact_thr", np.where(P >= thr, P, 0.0).astype(np.float32), ("z", "floor0.25"))
        for s in (12, 13):
            rec("preact", P, NESTED_POOL, seed=s)
        T = topk_matrix(P, K)
        rec("topk", T, FULL)
        rec("topk", T, NESTED_POOL, "position")
        for s in (12, 13):
            rec("topk", T, NESTED_POOL, seed=s)
        del T
        for arm in ("random_k", "global_thresh"):
            rec(arm, build_arm(arm, P, np.random.default_rng(7)), main3)
        rec("pca_64", pca_reduce(P, K), main3)
        for k in KS:
            if k in (64, 16384):
                continue                      # equal to topk and preact
            rec(f"topk{k}", topk_matrix(P, k), ("z", "floor0.25"))
        del P, E16
        gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[w{args.worker}] {assay} n={n} done", flush=True)


if __name__ == "__main__":
    main()
