#!/usr/bin/env python3
"""Re-running a published SAE-versus-dense comparison with and without per-feature z-scoring.

Tsui, Talreja and Aghazadeh (2025, "Sparse Autoencoders for Low-N Protein Function Prediction
and Design") report that ridge probes on SAE latents outperform or compete with probes on ESM-2
embeddings in low-N fitness prediction. Their released code (github.com/amirgroup-codes/LowNSAE,
linear_probe/run_probes.py, commit 71911962) fits

    scaler = StandardScaler().fit(X); Ridge(alpha).fit(scaler.transform(X), y)

on mean-pooled representations: the layer-24 activation of a LoRA-fine-tuned ESM-2 650M ("ft",
1,280 dims) and a Top-k SAE code (4,096 latents, k = 128) computed per residue and then
averaged ("sae"). Models are released at huggingface.co/ktalreja/LowNSAE.

This script reproduces their learning-curve protocol (holdout 10%, training sizes 6, 8, 24, 96,
384, 3 seeds x 3 reruns, a 10% validation split for the penalty, their alpha grid and random
number streams) using their SAE class and activation function, and changes only the feature
scaling inside the probe: their StandardScaler; centring only; a variance floor at the 25th
percentile of the training standard deviations; StandardScaler with test values of rare columns
(nonzero on fewer than 1% of training rows, or on at most one when the training set is small)
clipped to the training range; and a convention selected on validation among the first three.
The LoRA adapters (r = 8, alpha = 16 on query, key, value) are merged into the base weights,
which is equivalent to PEFT inference.

Phase 1 (GPU) writes outputs/lownsae/{dataset}_{ft,sae}.npy; phase 2 (CPU) writes
outputs/lownsae/{dataset}_results.csv.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers.utils.import_utils as _iu

_iu._torchvision_available = False
from safetensors.torch import load_file  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
DATASETS = ["DLG4_HUMAN_Faure_2021", "F7YBW8_MESOW_Ding_2023", "GFP_AEQVI_Sarkisyan_2016",
            "GRB2_HUMAN_Faure_2021", "SPG1_STRSG_Olson_2014", "SPG1_STRSG_Wu_2016"]
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
TRAIN_SIZES = [6, 8, 24, 96, 384]
LAYER, BATCH = 24, 64


def snapshot():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("ktalreja/LowNSAE",
                                  allow_patterns=["*/esm_ft/*", "*/sae/*/checkpoints/last.ckpt"]))


def load_models(ds, repo, code_dir, device):
    sys.path.insert(0, str(code_dir))
    from interprot.interprot.sae_model import SparseAutoencoder
    model = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D")
    ad = load_file(str(repo / ds / "esm_ft/adapter_model.safetensors"))
    scale = 16 / 8
    with torch.no_grad():
        for L in range(33):
            att = model.esm.encoder.layer[L].attention.self
            for name in ("query", "key", "value"):
                pre = f"base_model.model.esm.encoder.layer.{L}.attention.self.{name}"
                A, B = ad[f"{pre}.lora_A.weight"], ad[f"{pre}.lora_B.weight"]
                getattr(att, name).weight += scale * (B @ A)
    model = model.to(device).eval()
    sae = SparseAutoencoder(1280, 4096).to(device).eval()
    ck = torch.load(glob.glob(str(repo / ds / "sae/*/checkpoints/last.ckpt"))[0],
                    map_location="cpu", weights_only=False)["state_dict"]
    sae.load_state_dict({k[len("sae_model."):]: v for k, v in ck.items()}, strict=True)
    return model, sae


def embed(ds, repo, code_dir, out):
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model, sae = load_models(ds, repo, code_dir, device)
    df = pd.read_csv(ROOT / f"data/proteingym/DMS_ProteinGym_substitutions/{ds}.csv")
    seqs = df.mutated_sequence.tolist()
    n = len(seqs)
    ft = np.lib.format.open_memmap(out / f"{ds}_ft.npy", "w+", np.float32, (n, 1280))
    sa = np.lib.format.open_memmap(out / f"{ds}_sae.npy", "w+", np.float32, (n, 4096))
    with torch.inference_mode():
        for s in range(0, n, BATCH):
            enc = tok(seqs[s:s + BATCH], padding=True, return_tensors="pt").to(device)
            acts = model(**enc, output_hidden_states=True).hidden_states[LAYER]
            core = acts[:, 1:-1]                       # all sequences of a DMS share length
            ft[s:s + BATCH] = core.mean(1).float().cpu().numpy()
            sa[s:s + BATCH] = sae.get_acts(core).mean(1).float().cpu().numpy()
    ft.flush()
    sa.flush()
    np.save(out / f"{ds}_y.npy", df.DMS_score.to_numpy())
    print(f"{ds}: embedded {n}", flush=True)


class Scaled:
    """Column transform fitted on training rows; 'mode' selects the convention."""

    def __init__(self, mode, X):
        self.mode = mode
        self.mu = X.mean(0)
        sd = X.std(0)
        if mode == "standard":
            self.d = np.where(sd > 0, sd, 1.0)          # StandardScaler leaves constant columns at 1
        elif mode == "center":
            self.d = np.ones_like(sd)
        elif mode == "floor25":
            pos = sd[sd > 0]
            self.d = np.maximum(sd, np.quantile(pos, 0.25)) if len(pos) else np.ones_like(sd)
            self.d = np.where(self.d > 0, self.d, 1.0)
        elif mode == "clip_rare":
            self.d = np.where(sd > 0, sd, 1.0)
            Z = (X - self.mu) / self.d
            self.lo, self.hi = Z.min(0), Z.max(0)
            support = (X != X.min(0)).sum(0)
            self.rare = support <= max(1, int(0.01 * len(X)))
        else:
            raise ValueError(mode)

    def __call__(self, X):
        Z = (X - self.mu) / self.d
        if self.mode == "clip_rare":
            Z[:, self.rare] = np.clip(Z[:, self.rare], self.lo[self.rare], self.hi[self.rare])
        return Z


def grid(X_tr, y_tr, X_val, y_val, modes):
    best = None
    for mode in modes:
        for a in ALPHAS:
            sc = Scaled(mode, X_tr)
            m = Ridge(alpha=a).fit(sc(X_tr), y_tr)
            s = r2_score(y_val, m.predict(sc(X_val)))
            if best is None or s > best[0]:
                best = (s, mode, a)
    if best[0] != best[0]:                             # nan with one validation row
        best = (best[0], modes[0], ALPHAS[0])
    sc = Scaled(best[1], X_tr)
    return Ridge(alpha=best[2]).fit(sc(X_tr), y_tr), sc


def probes(ds, out):
    y = np.load(out / f"{ds}_y.npy")
    feats = {k: np.load(out / f"{ds}_{k}.npy", mmap_mode="r") for k in ("ft", "sae")}
    n = len(y)
    rows = []
    for seed in range(3):
        rng = np.random.RandomState(seed)
        hold = rng.choice(n, int(n * 0.1), replace=False)
        pool = np.setdiff1d(np.arange(n), hold)
        for rerun in range(3):
            rr = np.random.RandomState(seed + rerun * 1000)
            for size in TRAIN_SIZES:
                tr = rr.choice(pool, size, replace=False)
                vs = max(1, int(0.1 * len(tr)))
                rr.shuffle(tr)
                va, tr = tr[:vs], tr[vs:]
                for key, F in feats.items():
                    Xtr, Xva, Xte = (np.asarray(F[i], dtype=np.float64) for i in (tr, va, hold))
                    for conv, modes in (("standard", ["standard"]), ("center", ["center"]),
                                        ("floor25", ["floor25"]), ("clip_rare", ["clip_rare"]),
                                        ("selected", ["standard", "center", "floor25"])):
                        m, sc = grid(Xtr, y[tr], Xva, y[va], modes)
                        p = m.predict(sc(Xte))
                        rows.append(dict(dataset=ds, seed=seed, rerun=rerun, train_size=size,
                                         model=key, conv=conv, mode=sc.mode,
                                         test_spearman=spearmanr(y[hold], p).statistic,
                                         test_r2=r2_score(y[hold], p)))
        print(f"{ds}: seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(out / f"{ds}_results.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("embed", "probe"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--code-dir", type=Path, required=True,
                    help="clone of github.com/amirgroup-codes/LowNSAE")
    args = ap.parse_args()
    out = HERE / "outputs/lownsae"
    out.mkdir(parents=True, exist_ok=True)
    repo = snapshot()
    for ds in args.datasets:
        if args.phase == "embed" and not (out / f"{ds}_y.npy").exists():
            embed(ds, repo, args.code_dir, out)
        elif args.phase == "probe" and not (out / f"{ds}_results.csv").exists():
            probes(ds, out)


if __name__ == "__main__":
    main()
