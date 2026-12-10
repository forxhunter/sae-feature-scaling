#!/usr/bin/env python3
"""Per-residue classification probes on ESM-2 650M, layer 24 (E10 of outputs/prereg_round4.md).

Task: three-state secondary structure. Training proteins from the NetSurfP-2.0 training set
(10, 30, 100, 300, 1,000 proteins, three draws), validation on 100 further proteins of the
draw, test on CB513 (extract_esm2_ss.py writes the activations and the draws).

Representations: the dense activation (1,280), the released InterPLM L1 code (10,240), the
released InterProt Top-k code (4,096, k = 128) and the InterProt pre-Top-k code.

Probe: multinomial logistic regression with an L2 penalty on the weights and a free
intercept, the objective of scikit-learn's LogisticRegression,
    0.5 * ||W||^2 + C * sum_i cross-entropy_i,
minimized by L-BFGS on the GPU. C runs over 1e-4 ... 1e2 with a warm start from the previous
value; C is selected on validation log-loss, and C = 1 (the scikit-learn default) is also
reported without selection.

Conventions: none; z (StandardScaler: population standard deviation, scale 1 for a constant
feature); maxabs (MaxAbsScaler); center; zclip (the fits of z, with validation and test values
clipped to the range of the fitting data, feature by feature).

The intercept is free and is not penalized, so subtracting a constant from a feature changes
the intercept and nothing else: the fitted weights and every prediction are the same. "none"
and "center" are therefore one model, and it is fitted once and written under the name
"none". For the same reason z-scoring differs from "none" only by the division by the
standard deviation. Every fit is computed with the features centred on their training means,
which conditions the optimization and does not change the solution; --check compares a fit of
"none" with scikit-learn on the uncentred features.

The scaled matrix is never formed. With shift m and scale s per feature the logits are
X (s * W) - (m * s) W + b, which keeps the sparse codes sparse.

With --check the fit is compared with scikit-learn on 30 proteins, and a fit with permuted
training labels is evaluated.

With --c-min-exp -8 the grid of C is extended downwards to 1e-8 (eleven values) and the
output goes to outputs/study26_wide. This run was not in the plan: it was added after the
first results, in which the selected C lay at the lower end of the grid for several arms.

Output: outputs/study26/seed{S}_n{N}.csv (one row per representation, convention and C) and
outputs/study26/seed{S}_n{N}_proteins.csv (per test protein, for the selected C and for C = 1)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import study15_interplm as s15
import study24_interprot as ip

HERE = Path(__file__).resolve().parent
SIZES = (10, 30, 100, 300, 1000)
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)
REPS = ("dense", "l1", "topk", "preact")
FITS = ("none", "z", "maxabs")
SPARSE = {"l1", "topk"}
MAX_ITER = 2000
CHUNK = 20000
DEV = "cuda"


class Coder:
    """Codes of a block of residues, computed on the GPU from the stored activations."""

    def __init__(self):
        W, be, b = s15.load_sae(24)
        self.l1 = [torch.tensor(a, device=DEV) for a in (W, be, b)]
        w = ip.load_sae(24)
        self.ip = {k: torch.tensor(v, device=DEV) for k, v in w.items()}

    def __call__(self, H, rep):
        if rep == "dense":
            return H
        if rep == "l1":
            W, be, b = self.l1
            return torch.relu((H - b) @ W + be)
        Hd = H.double()
        mu = Hd.mean(1, keepdim=True)
        sd = Hd.std(1, keepdim=True)                      # unbiased, as study24_interprot.encode
        x = ((Hd - mu) / (sd + 1e-5)).float()
        P = torch.relu((x - self.ip["b_pre"]) @ self.ip["w_enc"] + self.ip["b_enc"])
        if rep == "preact":
            return P
        v, i = torch.topk(P, ip.K, dim=1)
        return torch.zeros_like(P).scatter_(1, i, v)


class Store:
    def __init__(self, o):
        d = o / "ss_store"
        self.acts = np.load(d / "acts_l24.npy", mmap_mode="r")
        r = np.load(d / "residues.npz")
        self.label, self.valid, self.pid = r["label"], r["valid"], r["protein"]
        self.prot = pd.read_csv(d / "proteins.csv")
        self.draws = json.load(open(d / "draws.json"))

    def rows(self, proteins):
        out = []
        for p in proteins:
            s, n = int(self.prot.start[p]), int(self.prot.length[p])
            out.append(s + np.flatnonzero(self.valid[s:s + n]))
        return np.concatenate(out)

    def test_rows(self):
        return self.rows(self.prot.index[self.prot.source == "cb513"])

    def H(self, rows):
        return torch.tensor(np.asarray(self.acts[rows]), device=DEV)


def build(store, coder, rows, rep):
    """Training matrix (sparse CSR or dense, float32) and per-feature statistics (float64)."""
    parts, n = [], len(rows)
    d = None
    for s in range(0, n, CHUNK):
        X = coder(store.H(rows[s:s + CHUNK]), rep)
        if d is None:
            d = X.shape[1]
            tot = torch.zeros(d, dtype=torch.float64, device=DEV)
            sq = torch.zeros_like(tot)
            lo = torch.full((d,), float("inf"), device=DEV)
            hi = torch.full((d,), float("-inf"), device=DEV)
        Xd = X.double()
        tot += Xd.sum(0)
        sq += (Xd * Xd).sum(0)
        lo = torch.minimum(lo, X.min(0).values)
        hi = torch.maximum(hi, X.max(0).values)
        parts.append(X.to_sparse_coo() if rep in SPARSE else X)
        del X, Xd
    X = torch.cat(parts).coalesce().to_sparse_csr() if rep in SPARSE else torch.cat(parts)
    mean = tot / n
    var = (sq / n - mean * mean).clamp_min(0.0)
    std = var.sqrt()
    # a feature that is constant in the fitting data has no scale; scikit-learn uses 1
    const = (hi - lo) == 0
    std = torch.where(const, torch.ones_like(std), std)
    amax = torch.maximum(hi.abs(), lo.abs()).double()
    amax = torch.where(amax == 0, torch.ones_like(amax), amax)
    return X, dict(mean=mean, std=std, amax=amax, lo=lo, hi=hi, n=n, d=d)


def shift_scale(st, conv):
    """Shift and scale of a convention. The shift is the training mean for every convention:
    with a free intercept it does not change the model (see the module docstring)."""
    one = torch.ones_like(st["mean"])
    if conv in ("none", "center"):
        return st["mean"], one
    if conv == "z":
        return st["mean"], 1.0 / st["std"]
    if conv == "maxabs":
        return st["mean"], 1.0 / st["amax"]
    raise ValueError(conv)


def logits(X, m, s, W, b):
    Ws = (s[:, None] * W).float()
    XW = torch.sparse.mm(X, Ws) if X.layout != torch.strided else X @ Ws
    return XW.double() - (m * s) @ W + b


def fit(X, y, m, s, C, W0=None, b0=None, max_iter=MAX_ITER):
    n, d = X.shape
    W = (torch.zeros(d, 3, dtype=torch.float64, device=DEV) if W0 is None else W0.clone()).requires_grad_()
    b = (torch.zeros(3, dtype=torch.float64, device=DEV) if b0 is None else b0.clone()).requires_grad_()
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, max_eval=int(1.5 * max_iter),
                            tolerance_grad=1e-7, tolerance_change=1e-14, history_size=20,
                            line_search_fn="strong_wolfe")

    def objective():
        ce = torch.nn.functional.cross_entropy(logits(X, m, s, W, b), y, reduction="sum")
        return (ce + 0.5 * (W * W).sum() / C) / n          # scikit-learn's objective / (C n)

    def closure():
        opt.zero_grad()
        f = objective()
        f.backward()
        return f

    opt.step(closure)
    f = closure()
    g = max(float(W.grad.abs().max()), float(b.grad.abs().max()))
    it = opt.state[opt._params[0]]["n_iter"]
    return W.detach(), b.detach(), dict(obj=float(f.detach()) * C * n, grad=g, iters=int(it))


@torch.no_grad()
def evaluate(store, coder, rows, rep, m, s, W, b, clip=None):
    """Per protein: residues, correct predictions, summed log-loss."""
    pid = torch.tensor(store.pid[rows].astype(np.int64), device=DEV)
    y = torch.tensor(store.label[rows].astype(np.int64), device=DEV)
    k = int(pid.max()) + 1
    cor = torch.zeros(k, dtype=torch.float64, device=DEV)
    ll = torch.zeros_like(cor)
    Ws = (s[:, None] * W).float()
    off = (m * s) @ W
    for a in range(0, len(rows), CHUNK):
        X = coder(store.H(rows[a:a + CHUNK]), rep)
        if clip is not None:
            X = torch.minimum(torch.maximum(X, clip[0]), clip[1])
        z = (X @ Ws).double() - off + b
        yy, pp = y[a:a + CHUNK], pid[a:a + CHUNK]
        cor.index_add_(0, pp, (z.argmax(1) == yy).double())
        ll.index_add_(0, pp, torch.nn.functional.cross_entropy(z, yy, reduction="none"))
    cnt = torch.bincount(pid, minlength=k).double()
    keep = cnt > 0
    ids = torch.nonzero(keep).squeeze(1)
    return pd.DataFrame(dict(protein=ids.cpu().numpy(), n=cnt[keep].cpu().numpy(),
                             correct=cor[keep].cpu().numpy(), loss=ll[keep].cpu().numpy()))


def summary(df):
    return dict(acc=float(df.correct.sum() / df.n.sum()), ll=float(df.loss.sum() / df.n.sum()))


def run(store, coder, seed, size, reps=REPS, permute=False, cs=CS):
    tr_p = store.draws[str(seed)]["train"][:size]
    va = store.rows(store.draws[str(seed)]["val"])
    te = store.test_rows()
    tr = store.rows(tr_p)
    y = torch.tensor(store.label[tr].astype(np.int64), device=DEV)
    if permute:
        y = y[torch.tensor(np.random.default_rng(seed + 99).permutation(len(tr)), device=DEV)]
    rows, prot = [], []
    for rep in reps:
        t0 = time.time()
        X, st = build(store, coder, tr, rep)
        clip = (st["lo"], st["hi"])
        for conv in FITS:
            m, s = shift_scale(st, conv)
            W = b = None
            per = {}
            for C in cs:
                W, b, info = fit(X, y, m, s, C, W, b)
                for name, cl in ((conv, None),) + ((("zclip", clip),) if conv == "z" else ()):
                    v = evaluate(store, coder, va, rep, m, s, W, b, cl)
                    t = evaluate(store, coder, te, rep, m, s, W, b, cl)
                    sv, stt = summary(v), summary(t)
                    rows.append(dict(seed=seed, size=size, n_train=st["n"], rep=rep, conv=name, C=C,
                                     val_acc=sv["acc"], val_ll=sv["ll"], test_acc=stt["acc"],
                                     test_ll=stt["ll"], **info))
                    per[(name, C)] = (sv["ll"], t)
            for name in {k[0] for k in per}:
                best = min((C for (nm, C) in per if nm == name), key=lambda C: per[(name, C)][0])
                for which, C in (("selected", best), ("default", 1.0)):
                    if (name, C) in per:
                        prot.append(per[(name, C)][1].assign(seed=seed, size=size, rep=rep, conv=name,
                                                             which=which, C=C))
        print(f"seed {seed} n {size} {rep}: {st['n']:,} residues x {st['d']:,} features, "
              f"{time.time() - t0:.0f} s", flush=True)
        del X
        torch.cuda.empty_cache()
    d = pd.DataFrame(rows)
    d["selected"] = d.groupby(["rep", "conv"]).val_ll.transform(lambda v: v == v.min())
    return d, pd.concat(prot, ignore_index=True)


def check(store, coder):
    """Agreement with scikit-learn on 30 proteins, and a fit on permuted labels.

    z: scikit-learn on StandardScaler output. none: scikit-learn on the centred features at
    both values of C, and on the uncentred features at the smaller C, which tests that the
    centring used here leaves the model unchanged.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    seed, size = 0, 30
    tr = store.rows(store.draws[str(seed)]["train"][:size])
    te = store.test_rows()
    y = torch.tensor(store.label[tr].astype(np.int64), device=DEV)
    yn, yt = y.cpu().numpy(), store.label[te]
    for rep in ("dense", "l1"):
        X, st = build(store, coder, tr, rep)
        Xn = (X.to_dense() if rep in SPARSE else X).double().cpu().numpy()
        Xt = np.concatenate([coder(store.H(te[a:a + CHUNK]), rep).double().cpu().numpy()
                             for a in range(0, len(te), CHUNK)])
        mu = Xn.mean(0)
        sc = StandardScaler().fit(Xn)
        designs = {"z": (sc.transform(Xn), sc.transform(Xt)), "none": (Xn - mu, Xt - mu),
                   "none, uncentred in scikit-learn": (Xn, Xt)}
        for name, (A, B) in designs.items():
            conv = name.split(",")[0]
            m, s = shift_scale(st, conv)
            for C in ((1e-2,) if "uncentred" in name else (1e-2, 1.0)):
                t0 = time.time()
                W, b, info = fit(X, y, m, s, C)
                t1 = time.time()
                mine = summary(evaluate(store, coder, te, rep, m, s, W, b))
                lr = LogisticRegression(C=C, tol=1e-8, max_iter=20000).fit(A, yn)
                p = lr.predict_log_proba(B)
                ref = dict(acc=float((p.argmax(1) == yt).mean()),
                           ll=float(-p[np.arange(len(yt)), yt].mean()))
                q = lr.predict_log_proba(A)
                obj = float(0.5 * (lr.coef_ ** 2).sum() - C * q[np.arange(len(yn)), yn].sum())
                print(f"[check] {rep} {name} C={C:g}: objective ours {info['obj']:.6f} "
                      f"scikit-learn {obj:.6f} (relative difference "
                      f"{(info['obj'] - obj) / obj:+.2e}); test accuracy {mine['acc']:.4f} | "
                      f"{ref['acc']:.4f}; test log-loss {mine['ll']:.4f} | {ref['ll']:.4f}; "
                      f"iterations {info['iters']}, largest gradient {info['grad']:.1e}; "
                      f"{t1 - t0:.0f} s ours, {time.time() - t1:.0f} s scikit-learn "
                      f"({int(lr.n_iter_.max())} iterations)", flush=True)
        del X, Xn, Xt, designs
    d, _ = run(store, coder, seed, size, reps=("dense", "l1"), permute=True, cs=(1e-2, 1.0))
    share = np.bincount(yt).max() / len(yt)
    print(f"[check] permuted training labels: test accuracy max {d.test_acc.max():.4f}, "
          f"median {d.test_acc.median():.4f}; share of the largest class {share:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--c-min-exp", type=int, default=-4,
                    help="smallest C is 10**this; the plan fixed -4. A run with -8 was added "
                         "after the first results showed the selected C at the lower end of "
                         "the grid; it writes to outputs/study26_wide")
    args = ap.parse_args()
    o = args.out_dir
    store, coder = Store(o), Coder()
    if args.check:
        check(store, coder)
        return
    cs = tuple(10.0 ** e for e in range(args.c_min_exp, 3))
    dst = o / ("study26" if args.c_min_exp == -4 else "study26_wide")
    dst.mkdir(exist_ok=True)
    for seed in args.seeds:
        for size in args.sizes:
            out = dst / f"seed{seed}_n{size}.csv"
            if out.exists():
                continue
            d, p = run(store, coder, seed, size, cs=cs)
            p.to_csv(dst / f"seed{seed}_n{size}_proteins.csv", index=False)
            d.to_csv(out, index=False)
            print(f"seed {seed} n {size} done", flush=True)


if __name__ == "__main__":
    main()
