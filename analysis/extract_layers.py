#!/usr/bin/env python3
"""Dense activations at three further ESMC-6B depths, for a replication across SAEs.

Every result in the stage decomposition comes from one released SAE (layer 60). The
all-layers release ships a separately trained Top-k SAE (k=64, 16,384 latents) for every
block, so repeating the decomposition at other depths tests the finding on three further
SAEs without retraining anything.

The forward pass, tokenization, 1,024-token window and row filter are the ones used for the
layer-60 stores (scaleup_extract.py), and the rows are written in the same order, so labels
and positions can be taken from those stores. Block L is hidden_states[L - 1], the same
convention that maps the layer-60 SAE to hidden_states[59].

Output: outputs/layer_stores/{assay}.pt with dense[L] for L in LAYERS
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import time

import pandas as pd
import torch

from extract_dense_l60 import MAX_LEN, build_model

HERE = Path(__file__).resolve().parent
LAYERS = (20, 40, 60, 70)  # 60 is read back only to check against the existing store


def extract(model, seqs, positions, device):
    inputs = model._tokenize(seqs).to(device)
    with torch.inference_mode():
        out = model(inputs)
        b = inputs.shape[0]
        tok = torch.tensor([p + 1 for p in positions], device=device)  # BOS offset
        res = {L: out.hidden_states[L - 1][torch.arange(b, device=device), tok].float().cpu()
               for L in LAYERS}
    del inputs, out
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    src = args.out_dir / "scaleup_stores"
    dst = args.out_dir / "layer_stores"
    dst.mkdir(exist_ok=True)
    man_dir = args.out_dir / "scaleup_manifests"
    names = sorted(p.stem for p in src.glob("*.pt"))
    todo = [a for a in names if not (dst / f"{a}.pt").exists()]
    print(f"[setup] {len(names)} assays, {len(todo)} to do", flush=True)
    if not todo:
        return
    model = build_model(args.device, torch.float16)

    for k, assay in enumerate(todo, 1):
        ref = torch.load(src / f"{assay}.pt", map_location="cpu", weights_only=False)
        man = pd.read_csv(man_dir / f"{assay}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        seqs = [str(s)[:MAX_LEN] for s in var["sequence"]]
        poss = [int(p) for p in var["position"]]
        keep = [i for i, p in enumerate(poss) if p < MAX_LEN]
        var = var.iloc[keep].reset_index(drop=True)
        seqs = [seqs[i] for i in keep]
        poss = [poss[i] for i in keep]
        if var["mutant"].astype(str).tolist() != ref["keys"]:
            raise RuntimeError(f"{assay}: row order differs from the layer-60 store")
        n = len(var)
        order = sorted(range(n), key=lambda i: len(seqs[i]))
        out = {L: [None] * n for L in LAYERS}
        t0 = time()
        bs, cur = args.batch_size, 0
        while cur < n:
            end = min(cur + bs, n)
            try:
                idx = order[cur:end]
                chunk = extract(model, [seqs[i] for i in idx], [poss[i] for i in idx],
                                args.device)
                for L in LAYERS:
                    for j, i in enumerate(idx):
                        out[L][i] = chunk[L][j]
                cur, bs = end, args.batch_size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
        dense = {L: torch.stack(out[L]).to(torch.float16) for L in LAYERS}
        a, b = dense.pop(60).float(), ref["dense"].float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=1).min().item()
        if cos < 0.999:
            raise RuntimeError(f"{assay}: layer-60 readback disagrees with the store (cos {cos:.4f})")
        torch.save(dict(keys=ref["keys"], dense=dense), dst / f"{assay}.pt")
        dt = time() - t0
        print(f"[{k}/{len(todo)}] {assay}: n={n} {dt:.0f}s ({n / dt:.1f} seq/s, layer-60 min cos {cos:.5f})", flush=True)
        del out, dense, ref
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
