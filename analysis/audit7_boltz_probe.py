"""Run B1 of outputs/audit_round7_plan.md, step 3: the residue probes of the Boltz-1 probing study.

The probe of EvolvereLabs/Boltz-interp (commit 3f99955), `decodability/linear_probe.py`, is
re-implemented: columns of zero variance removed, `GroupKFold(5)` by protein,
`StandardScaler` fitted in each fold, `LogisticRegression(class_weight="balanced", C=1,
solver="lbfgs", max_iter=2000)`, out-of-fold probabilities scored by the per-domain F1 of
`benchmark_f1.py` (precision over residues, recall over contiguous annotated segments, best
of five percentile thresholds). Inputs are in float32, as there.

Representations: the single representation of the trunk ("raw", 384 values) and the code of
the public Top-k SAE of the same layer (2,048 latents, 256 active), seeds 1 to 3.
Arms: std (published), std_clip (held-out standardized values clipped to the range of the
fitting values of each column; same fitted model as std), center, none. The centred and
unscaled arms of the SAE code are fitted for seed 1 only.

Usage:  gpuq run --mem 0 --ncpu 5 -- python audit7_boltz_probe.py /path/to/Boltz-interp raw|sae|control [--act main]
Output: outputs/audit7_boltz/probe_<stage>.csv, folds_<stage>.csv, sae_check.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_boltz"
HF = "https://huggingface.co/evolve-away/Boltz1-SAEs-L2/resolve/main"
LAYERS, SEEDS, SETS = (20, 47), (1, 2, 3), ("secondary", "swissprot")
PCTS = (50.0, 75.0, 90.0, 95.0, 99.0)
MIN_POSITIVE = 5
ARMS = ("std", "std_clip", "center", "none")


# ----------------------------------------------------------------------------- data
def run_dir(layer: int, seed: int) -> str:
    return f"layer{layer}/pairformer{layer}_topk256_lat2048_demean_longtrain500000_l2_3e-3_seed{seed}"


def fetch_sae(layer: int, seed: int) -> Path:
    d = OUT / "sae" / run_dir(layer, seed)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "mean_vector.npy", "checkpoint_step_500000.pt", "eval_step_500000.json"):
        if not (d / name).exists():
            urllib.request.urlretrieve(f"{HF}/{run_dir(layer, seed)}/{name}", str(d / name))
    return d


def load_sae(layer: int, seed: int) -> dict:
    d = fetch_sae(layer, seed)
    cfg = json.loads((d / "config.json").read_text())
    state = torch.load(d / "checkpoint_step_500000.pt", map_location="cpu", weights_only=True)["model_state"]
    assert not cfg.get("tie_weights", False)
    return dict(cfg=cfg, k=int(cfg["k"]), W=state["encoder.weight"].float(), b=state["encoder.bias"].float(),
                Wd=state["decoder.weight"].float(), bd=state["decoder.bias"].float(),
                mean=torch.from_numpy(np.load(d / "mean_vector.npy").astype(np.float32))
                if cfg.get("demean_embeddings", False) else None,
                pre_bias=bool(cfg.get("pre_encoder_bias", False)), norm_dec=bool(cfg.get("normalize_decoder", False)),
                published=json.loads((d / "eval_step_500000.json").read_text()))


def encode(sae: dict, raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Top-k code of `sae_utils.TopKSAE.encode`, and the reconstruction error of `eval_sae.py`."""
    x = torch.from_numpy(raw)
    if sae["mean"] is not None:
        x = x - sae["mean"]
    codes, se = [], 0.0
    Wd = sae["Wd"] / sae["Wd"].norm(dim=0, keepdim=True).clamp_min(1e-6) if sae["norm_dec"] else sae["Wd"]
    with torch.no_grad():
        for i in range(0, len(x), 8192):
            xb = x[i:i + 8192]
            pre = torch.relu((xb - sae["bd"] if sae["pre_bias"] else xb) @ sae["W"].T + sae["b"])
            val, idx = torch.topk(pre, k=sae["k"], dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, idx, val)
            se += float(((z @ Wd.T + sae["bd"] - xb) ** 2).sum())
            codes.append(z.numpy())
    z = np.concatenate(codes)
    xn = x.numpy().astype(np.float64)
    var = float((xn ** 2).mean(0).mean() - (xn.mean(0) ** 2).mean())
    return z, dict(relative_mse_mean=se / x.numel() / var, published_relative_mse_mean=sae["published"].get("relative_mse_mean"),
                   mean_active=float((z > 0).sum(1).mean()), fraction_latents_active=float(((z > 0).sum(0) > 0).mean()),
                   published_fraction_features_active=sae["published"].get("fraction_features_active"))


def load_set(name: str, layer: int, act: str):
    """Raw activations and labels of one concept set, proteins in sorted order."""
    lab = np.load(OUT / "labels" / f"{name}.npz")
    ids = [p for p in sorted(str(i) for i in lab["ids"]) if (OUT / f"act_{act}" / p / f"L{layer}_rec1.npy").exists()]
    raw = [np.load(OUT / f"act_{act}" / p / f"L{layer}_rec1.npy") for p in ids]
    Y = [lab[f"y_{p}"] for p in ids]
    assert all(a.shape[0] == y.shape[0] for a, y in zip(raw, Y))
    offsets = np.concatenate([[0], np.cumsum([a.shape[0] for a in raw])]).astype(np.int64)
    return np.concatenate(raw).astype(np.float32), np.concatenate(Y).astype(np.uint8), offsets, ids, [str(c) for c in lab["concepts"]]


def committed(repo: Path, name: str, layer: int) -> dict:
    p = repo / "decodability/data/sae_explore/layer_sweep_rec1/benchmark" / f"layer{layer}" / f"{name}_agg.json"
    d = json.loads(p.read_text())
    return dict(n_proteins=d["n_proteins"], n_residues=d["n_residues"], per_concept=d["per_concept"])


# ----------------------------------------------------------------------------- scoring
def per_domain_f1(prob: np.ndarray, y: np.ndarray, offsets: np.ndarray) -> tuple[float, float]:
    """Best F1 over the percentile thresholds: residue precision, segment recall."""
    y = y.astype(bool)
    p32 = prob.astype(np.float32)
    pos = p32[p32 > 0]
    if pos.size == 0:
        return 0.0, float("nan")
    first = np.zeros(len(y), dtype=bool)
    first[offsets[:-1]] = True
    prev = np.concatenate([[False], y[:-1]]) & ~first
    dom = np.cumsum(y & ~prev)
    n_dom = int(dom[np.nonzero(y)[0][-1]])
    best, best_pct = 0.0, float("nan")
    for pct, thr in zip(PCTS, np.percentile(pos, PCTS).astype(np.float32)):
        pred = p32 >= thr
        n_pred = int(pred.sum())
        precision = float((pred & y).sum()) / n_pred if n_pred else 0.0
        recall = len(np.unique(dom[pred & y])) / n_dom
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        if f1 > best:
            best, best_pct = f1, pct
    return best, best_pct


# ----------------------------------------------------------------------------- probe
def scale(Xtr, Xte, arm):
    if arm == "none":
        return Xtr, Xte, None
    sc = StandardScaler(with_std=(arm != "center")).fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    return Ztr, Zte, (np.clip(Zte, Ztr.min(0), Ztr.max(0)) if arm == "std" else None)


def one_fit(X, y, tr, te, arm):
    """Out-of-fold probabilities of one fold for one fitted model (two arms when arm is 'std')."""
    if y[tr].sum() == 0:
        return {}
    Ztr, Zte, Zclip = scale(X[tr], X[te], arm)
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, solver="lbfgs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(Ztr, y[tr])
    out = {arm: clf.predict_proba(Zte)[:, 1]}
    if Zclip is not None:
        out["std_clip"] = clf.predict_proba(Zclip)[:, 1]
    out["n_iter"] = int(clf.n_iter_[0])
    return out


def fold_description(X, folds, sparse):
    rows = []
    for i, (tr, te) in enumerate(folds):
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        out = (Zte < Ztr.min(0)) | (Zte > Ztr.max(0))
        rows.append(dict(fold=i, n_fit=len(tr), n_held_out=len(te), columns=X.shape[1],
                         rare_lt1pct=int(((X[tr] != 0).sum(0) < 0.01 * len(tr)).sum()) if sparse else np.nan,
                         zero_var_in_fit=int((X[tr].std(0) == 0).sum()),
                         held_out_outside_range=int(out.sum()), share_outside=float(out.mean()),
                         max_abs_z_held_out=float(np.abs(Zte).max()), max_abs_z_fit=float(np.abs(Ztr).max())))
    return rows


def probe(X, Y, offsets, concepts, arms, n_jobs, tag):
    """F1 of every concept under every arm. Returns result rows and fold descriptions."""
    X = np.ascontiguousarray(X[:, X.std(axis=0) > 0.0])
    groups = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    folds = list(GroupKFold(n_splits=5).split(X, groups=groups))
    todo = [(c, i, a) for c in range(len(concepts)) if Y[:, c].sum() >= MIN_POSITIVE
            for i in range(5) for a in arms if a != "std_clip"]
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(delayed(one_fit)(X, Y[:, c].astype(np.int64), *folds[i], a) for c, i, a in todo)
    rows = []
    for c in sorted({c for c, _, _ in todo}):
        oof = {a: np.zeros(len(X)) for a in arms}
        iters = {a: [] for a in arms}
        for (cc, i, a), r in zip(todo, res):
            if cc != c:
                continue
            for name in (a, "std_clip"):
                if name in r and name in oof:
                    oof[name][folds[i][1]] = r[name]
                    iters[name].append(r["n_iter"])
        for a in arms:
            f1, pct = per_domain_f1(oof[a], Y[:, c], offsets)
            rows.append(dict(concept=concepts[c], arm=a, f1=f1, threshold_pct=pct, pos_residues=int(Y[:, c].sum()),
                             max_iter_reached=int(sum(n >= 2000 for n in iters[a]))))
    print(f"{tag}: {len(todo)} fits, {X.shape[1]} columns, {time.time() - t0:.0f} s", flush=True)
    return rows, fold_description(X, folds, sparse=tag.endswith("sae"))


def swap_labels(Y, offsets):
    """Negative control: each protein receives the labels of its neighbour in the order of length."""
    n = np.diff(offsets)
    order = np.argsort(n, kind="stable")
    partner = np.arange(len(n))
    for a, b in zip(order[0::2], order[1::2]):
        partner[a], partner[b] = b, a
    if len(order) % 2:
        partner[order[-1]] = order[-2]
    out = np.zeros_like(Y)
    for p, q in enumerate(partner):
        m = min(n[p], n[q])
        out[offsets[p]:offsets[p] + m] = Y[offsets[q]:offsets[q] + m]
    return out


def main() -> None:
    repo, stage = Path(sys.argv[1]), sys.argv[2]
    act = sys.argv[sys.argv.index("--act") + 1] if "--act" in sys.argv else "main"
    n_jobs = int(os.environ.get("OMP_NUM_THREADS", "4"))
    rows, folds, checks = [], [], []
    for layer in ((47,) if stage == "control" else LAYERS):
        for name in SETS:
            raw, Y, offsets, ids, concepts = load_set(name, layer, act)
            ref = committed(repo, name, layer)
            base = dict(layer=layer, concept_set=name, n_proteins=len(ids), n_residues=len(raw),
                        committed_n_proteins=ref["n_proteins"], committed_n_residues=ref["n_residues"])
            print(base, flush=True)
            jobs = []
            if stage == "raw":
                jobs.append(("raw", raw, ARMS, "raw"))
            elif stage == "control":
                Y = swap_labels(Y, offsets)
                jobs.append(("raw", raw, ("std",), "raw"))
            else:
                for seed in SEEDS:
                    z, chk = encode(load_sae(layer, seed), raw)
                    checks.append(dict(layer=layer, concept_set=name, seed=seed, **chk))
                    jobs.append((f"sae_seed{seed}", z, ARMS if seed == 1 else ("std", "std_clip"), "sae"))
            for rep, X, arms, kind in jobs:
                r, f = probe(X, Y, offsets, concepts, arms, n_jobs, f"layer {layer} {name} {rep} {kind}")
                for row in r:
                    pc = ref["per_concept"].get(row["concept"], {})
                    rows.append(dict(base, representation=rep, **row,
                                     committed_f1=pc.get("probe_raw_f1") if rep == "raw" else pc.get("probe_sae_f1_mean")))
                folds += [dict(base, representation=rep, **x) for x in f]
                pd.DataFrame(rows).to_csv(OUT / f"probe_{stage}.csv", index=False)
                pd.DataFrame(folds).to_csv(OUT / f"folds_{stage}.csv", index=False)
    if checks:
        pd.DataFrame(checks).to_csv(OUT / "sae_check.csv", index=False)
    print("wrote", OUT / f"probe_{stage}.csv", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
