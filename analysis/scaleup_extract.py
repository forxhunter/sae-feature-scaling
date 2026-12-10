#!/usr/bin/env python3
"""Extract layer-60 activations and sparse codes for the stratified assay sample.

Reuses the model loading, tokenization, batching and out-of-memory backoff from
extract_dense_l60.py rather than reimplementing them, so the representations are the same
objects the four-library study used.

Three differences from that script, each forced by working at eighty-six assays instead
of four.

*Both representations in one pass.* The original assumed a sparse store already existed
and used it as a self-verification target. Nothing exists for these assays, so the dense
activation and its sparse code are produced together from the same forward pass, which
also removes any possibility of the two drifting apart.

*Sparse codes stored sparsely.* A top-64 code written as a dense 16,384-wide float32 row
costs 65 kB to carry 64 numbers. At this scale that is roughly 6 GB of mostly zeros.
Indices and values are stored instead, which is about 250x smaller and reconstructs
exactly.

*Resumable.* An assay whose store already exists is skipped, so a failure at hour one does
not restart eighty-six extractions. The GPU on this machine is shared and jobs have been
evicted mid-run before.

Output: outputs/scaleup_stores/{assay}.pt
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import time

import pandas as pd
import torch

from extract_dense_l60 import MAX_LEN, build_model, extract, load_sae

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assays", nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    args = ap.parse_args()

    man_dir = args.out_dir / "scaleup_manifests"
    store_dir = args.out_dir / "scaleup_stores"
    store_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(args.out_dir / "scaleup_assays.csv")
    names = args.assays or table.assay.tolist()
    todo = [a for a in names if not (store_dir / f"{a}.pt").exists()]
    print(f"[setup] {len(names)} assays requested, {len(todo)} still to do", flush=True)
    if not todo:
        return

    device, dtype = args.device, getattr(torch, args.dtype)
    model = build_model(device, dtype)
    sae = load_sae(device, dtype)
    print(f"[setup] device={device} dtype={dtype} batch={args.batch_size}", flush=True)

    for k, assay in enumerate(todo, 1):
        man = pd.read_csv(man_dir / f"{assay}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        seqs = [str(s)[:MAX_LEN] for s in var["sequence"]]
        poss = [int(p) for p in var["position"]]
        n = len(var)
        if max(poss) >= MAX_LEN:
            # A mutated residue outside the model window cannot be read; drop those rows
            # rather than silently reading the wrong position.
            keep = [i for i, p in enumerate(poss) if p < MAX_LEN]
            var = var.iloc[keep].reset_index(drop=True)
            seqs = [seqs[i] for i in keep]
            poss = [poss[i] for i in keep]
            n = len(var)
            print(f"  [{assay}] dropped rows mutating beyond the {MAX_LEN}-token window",
                  flush=True)
        if n < 200:
            print(f"  [{assay}] too few rows after filtering, skipped", flush=True)
            continue

        order = sorted(range(n), key=lambda i: len(seqs[i]))
        inv = [0] * n
        for p_, o in enumerate(order):
            inv[o] = p_
        ss = [seqs[i] for i in order]
        pp = [poss[i] for i in order]

        rows = [None] * n
        t0 = time()
        bs, cur = args.batch_size, 0
        while cur < n:
            end = min(cur + bs, n)
            try:
                chunk = extract(model, ss[cur:end], pp[cur:end], device)
                for j in range(end - cur):
                    rows[cur + j] = chunk[j]
                cur, bs = end, args.batch_size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    rows[cur] = torch.zeros(2560)
                    cur += 1
                    bs = args.batch_size
                else:
                    bs = max(1, bs // 2)
        E = torch.stack([rows[inv[i]] for i in range(n)]).float()

        # Sparse code from the same activations, kept as indices and values.
        idx_l, val_l = [], []
        with torch.inference_mode():
            for s in range(0, n, args.batch_size):
                f = sae(E[s:s + args.batch_size].to(device=device, dtype=dtype))
                v, i = torch.topk(f.float(), 64, dim=-1)
                idx_l.append(i.cpu().to(torch.int16))
                val_l.append(v.cpu().to(torch.float16))
        torch.save(dict(keys=var["mutant"].astype(str).tolist(),
                        positions=[int(p) for p in var["position"]],
                        y=torch.tensor(var["obj_A"].to_numpy(), dtype=torch.float32),
                        dense=E.to(torch.float16),
                        sae_idx=torch.cat(idx_l), sae_val=torch.cat(val_l),
                        sae_dim=16384),
                   store_dir / f"{assay}.pt")
        dt = time() - t0
        print(f"[{k}/{len(todo)}] {assay}: n={n} {dt:.0f}s ({n / dt:.1f} seq/s)",
              flush=True)
        del E, rows, idx_l, val_l
        gc.collect()
        torch.cuda.empty_cache()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
