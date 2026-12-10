#!/usr/bin/env python3
"""Two further read-outs on the block-60 representations: lasso and a one-hidden-layer MLP.

Every other result uses ridge. This script repeats the comparison of the
dense input, the pre-Top-k code and the Top-k code with an L1-penalized linear model and
with a small nonlinear model, under per-feature z-scoring and under conventions that bound
rare latents (CONVS below). Folds,
the random 15% validation split and the scoring are those of study13_main.py.

lasso  path of 20 penalties from alpha_max down to alpha_max * 1e-3 (coordinate descent),
       penalty selected by validation R^2.
mlp    one hidden layer of 256 ReLU units, Adam (lr 1e-3), full batch, 300 epochs, weight
       decay in {1e-4, 1e-2}; weight decay and the stopping epoch (every 10 epochs) selected
       by validation R^2; seed fixed per assay and fold.

--family interplm --layer L applies the same read-outs to the dense input and the released
L1 code of the InterPLM SAE at layer L of ESM-2 650M (stores and encoder of
study15_interplm.py).

--mlp-grid tuned widens the MLP search: hidden width in {64, 256, 1024} crossed with weight
decay in {1e-4, 1e-2, 1}; configuration and stopping epoch are selected by validation R^2
separately for each representation, convention and fold, and the selected configuration
is written to the column picks.

Output: outputs/study20/{model}/{assay}.csv  (rep, conv, r2, spearman)
        outputs/study20/{model}_interplm_l{L}/{assay}.csv
        outputs/study20/mlp_tuned[_interplm_l{L}]/{assay}.csv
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
from study13_main import K, inner_split, random_folds

HERE = Path(__file__).resolve().parent
# Lasso is compared under z-scoring and centring. For the MLP centring changes the scale of
# the inputs and with it the optimization (the dense input underfits at a fixed learning
# rate), so the bounded conventions used there keep unit scale: a variance floor at the 25th
# percentile, and z-scoring with validation and test values clipped to the fitting range.
CONVS = {"lasso": ("z", "center"), "mlp": ("z", "floor0.25", "zclip")}


def scale(X, tr, conv):
    Xtr = X[tr]
    sd = Xtr.std(axis=0)
    live = sd > 0
    mu = Xtr[:, live].mean(axis=0)
    if conv == "center":
        s = np.ones(int(live.sum()), dtype=X.dtype)
    elif conv == "floor0.25":
        s = np.maximum(sd[live], np.quantile(sd[live], 0.25))
    else:
        s = sd[live]
    S = ((X[:, live] - mu) / s).astype(np.float32)
    if conv == "zclip":
        np.clip(S, S[tr].min(axis=0), S[tr].max(axis=0), out=S)   # fitting rows are unchanged
    return S


LASSO_ITER = 2000
LASSO_EPS, LASSO_N = 1e-3, 20     # ratio of the smallest to the largest penalty; path points


def fit_lasso(S, y, tr, va, te):
    from sklearn.linear_model import lasso_path
    c = float(y[tr].mean())
    A = np.asfortranarray(S[tr].astype(np.float64))
    alphas, coefs, _, n_iter = lasso_path(A, y[tr] - c, eps=LASSO_EPS, n_alphas=LASSO_N, max_iter=LASSO_ITER,
                                          tol=1e-3, return_n_iter=True)
    best = None
    for i in range(coefs.shape[1]):
        sc = r2(y[va], S[va].astype(np.float64) @ coefs[:, i] + c)
        if best is None or sc > best[0]:
            best = (sc, i)
    # Coordinate descent can stop at the iteration limit for the smallest penalties of the
    # path. The record says which path point was selected, whether that point converged, and
    # how many points of the path did not.
    done = np.asarray(n_iter) < LASSO_ITER
    pick = f"{best[1]}|{int(done[best[1]])}|{int((~done).sum())}"
    return S[te].astype(np.float64) @ coefs[:, best[1]] + c, pick


def fit_mlp(S, y, tr, va, te, seed, device, widths=(256,), wds=(1e-4, 1e-2)):
    """Returns (test predictions, 'width|weight decay|epoch' of the selected model)."""
    c, sc_y = float(y[tr].mean()), float(y[tr].std()) or 1.0
    Xtr = torch.tensor(S[tr], device=device)
    Xva = torch.tensor(S[va], device=device)
    Xte = torch.tensor(S[te], device=device)
    ytr = torch.tensor((y[tr] - c) / sc_y, dtype=torch.float32, device=device)
    best = None
    for width, wd in ((w, d) for w in widths for d in wds):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(S.shape[1], width), torch.nn.ReLU(),
                                  torch.nn.Linear(width, 1)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        for ep in range(1, 301):
            opt.zero_grad()
            loss = ((net(Xtr).squeeze(1) - ytr) ** 2).mean()
            loss.backward()
            opt.step()
            if ep % 10 == 0:
                with torch.no_grad():
                    pv = net(Xva).squeeze(1).double().cpu().numpy() * sc_y + c
                    sc = r2(y[va], pv)
                    if np.isfinite(sc) and (best is None or sc > best[0]):
                        best = (sc, net(Xte).squeeze(1).double().cpu().numpy() * sc_y + c,
                                f"{width}|{wd:g}|{ep}")
        del net, opt
    if best is None:
        return np.full(len(te), c), "none"
    return best[1], best[2]


def main() -> None:
    global LASSO_ITER, LASSO_EPS, LASSO_N
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("lasso", "mlp"), required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--family", choices=("esmc60", "interplm"), default="esmc60")
    ap.add_argument("--layer", type=int, default=24, help="ESM-2 layer for --family interplm")
    ap.add_argument("--mlp-grid", choices=("default", "tuned", "wide"), default="default")
    ap.add_argument("--tag", default="", help="suffix of the output directory, for a repeat run")
    ap.add_argument("--lasso-iter", type=int, default=LASSO_ITER,
                    help="iteration limit of each point of the lasso path (sensitivity run)")
    ap.add_argument("--lasso-eps", type=float, default=LASSO_EPS,
                    help="smallest penalty of the lasso path as a fraction of the largest (sensitivity run)")
    ap.add_argument("--lasso-n", type=int, default=LASSO_N, help="points of the lasso path")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--assays", nargs="*", default=None)
    ap.add_argument("--reverse", action="store_true",
                    help="take the worker's assays in reverse order; a second set of workers "
                         "started with this flag meets the first set in the middle")
    args = ap.parse_args()
    LASSO_ITER, LASSO_EPS, LASSO_N = args.lasso_iter, args.lasso_eps, args.lasso_n
    tuned = args.model == "mlp" and args.mlp_grid != "default"
    grid = {}
    if tuned:
        # "wide" was added after the largest weight decay of "tuned" was selected in most
        # folds (Amendment 4 of outputs/prereg_round3.md).
        grid = (dict(widths=(64, 256, 1024), wds=(1e-4, 1e-2, 1.0)) if args.mlp_grid == "tuned"
                else dict(widths=(16, 64, 256, 1024), wds=(1e-4, 1e-2, 1.0, 10.0, 100.0)))
    name = args.model + ({"default": "", "tuned": "_tuned", "wide": "_wide"}[args.mlp_grid]
                         if args.model == "mlp" else "")
    if args.family == "interplm":
        from study15_interplm import load_sae
        W_l1, be_l1, b_l1 = load_sae(args.layer)
        name += f"_interplm_l{args.layer}"
    else:
        W_enc, b_dec = load_sae_weights()
    name += args.tag
    dst = args.out_dir / "study20" / name
    dst.mkdir(parents=True, exist_ok=True)
    names = args.assays or sorted(pd.read_csv(args.out_dir / "study7_stages_fair.csv").assay)
    names = [a for i, a in enumerate(names) if i % args.n_workers == args.worker]
    if args.reverse:
        names = names[::-1]
    for assay in names:
        if (dst / f"{assay}.csv").exists():
            continue
        d = torch.load(args.out_dir / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        y = d["y"].numpy().astype(np.float64)
        if args.family == "interplm":
            st = torch.load(args.out_dir / "esm2_stores" / f"{assay}.pt", weights_only=False)
            y = y[np.asarray(st["kept_rows"])]
            H = st["dense"][args.layer].numpy().astype(np.float32)
            reps = (("dense", H),
                    ("sae", np.maximum((H - b_l1) @ W_l1 + be_l1, 0.0).astype(np.float32)))
        else:
            E = d["dense"].float().numpy()
            Z = ((E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-5)).astype(np.float32)
            P = np.maximum((Z - b_dec) @ W_enc, 0.0).astype(np.float32)
            del Z
            reps = (("dense", E), ("preact", P), ("topk", topk_matrix(P, K)))
        n = len(y)
        assign = random_folds(n, 5, 11)
        base = zlib.crc32(assay.encode())
        rows = []
        for rep, X in reps:
            for conv in CONVS[args.model]:
                pred, picks = np.zeros(n), []
                for f in range(5):
                    te = np.flatnonzero(assign == f)
                    tr, va = inner_split(np.flatnonzero(assign != f), f, "random")
                    S = scale(X, tr, conv)
                    if args.model == "lasso":
                        pred[te], pick = fit_lasso(S, y, tr, va, te)
                        picks.append(pick)
                    else:
                        pred[te], pick = fit_mlp(S, y, tr, va, te, base + f, args.device, **grid)
                        picks.append(pick)
                    del S
                rho = stats.spearmanr(y, pred).statistic if np.std(pred) > 0 else np.nan
                row = dict(assay=assay, rep=rep, conv=conv, r2=r2(y, pred), spearman=rho)
                if tuned:
                    row["picks"] = ";".join(picks)
                if args.model == "lasso":
                    row["lasso_sel"] = ";".join(picks)   # per fold: index|converged|unconverged points
                rows.append(row)
            gc.collect()
        pd.DataFrame(rows).to_csv(dst / f"{assay}.csv", index=False)
        print(f"[{name} w{args.worker}] {assay} n={n} "
              + " ".join(f"{r['rep']}|{r['conv']}={r['r2']:+.3f}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
