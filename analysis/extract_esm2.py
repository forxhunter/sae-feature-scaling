#!/usr/bin/env python3
"""ESM-2 650M activations at the mutated residue, for the InterPLM SAE replication.

The InterPLM release provides L1-penalized ReLU SAEs (10,240 latents) for several layers of
ESM-2 650M. Unlike the Top-k SAEs of ESMC-6B, their released code has no hard sparsity cut,
so the code that users probe is the analogue of our pre-Top-k code. This script extracts the
residue representation of every variant of the 84 assays at layers 18, 24 and 30 (HF
hidden_states[L], index 0 being the embeddings), in float32.

ESM-2 reads at most 1,022 residues; sequences are truncated to their first 1,022 residues
and variants whose site lies beyond are dropped. Rows otherwise follow the layer-60 stores,
so labels and positions are taken from them (kept_rows marks the rows retained).

Output: outputs/esm2_stores/{assay}.pt
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers.utils.import_utils as _iu

_iu._torchvision_available = False          # the installed torchvision does not match torch
from transformers import AutoTokenizer, EsmModel  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYERS = (18, 24, 30)
MAX_RES = 1022


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    ap.add_argument("--dst", default="esm2_stores",
                    help="store directory under outputs/; other layers go to their own directory")
    args = ap.parse_args()
    layers = tuple(args.layers)
    o = HERE / "outputs"
    dst = o / args.dst
    dst.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D",
                                     add_pooling_layer=False).eval().cuda()
    names = sorted(pd.read_csv(o / "study7_stages_fair.csv").assay)
    for i, assay in enumerate(names, 1):
        if (dst / f"{assay}.pt").exists():
            continue
        ref = torch.load(o / "scaleup_stores" / f"{assay}.pt", weights_only=False)
        man = pd.read_csv(o / "scaleup_manifests" / f"{assay}.csv")
        var = man[man["split"] != "wt"].reset_index(drop=True)
        var = var[var.position < 1024].reset_index(drop=True)
        assert var.mutant.astype(str).tolist() == ref["keys"], assay
        keep = (var.position < MAX_RES).values
        seqs = [str(s)[:MAX_RES] for s in var.sequence]
        pos = var.position.values
        out = {L: np.zeros((len(var), 1280), np.float32) for L in layers}
        idx = np.flatnonzero(keep)
        order = idx[np.argsort([len(seqs[j]) for j in idx])]
        bs = 16
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                enc = tok([seqs[j] for j in b], return_tensors="pt", padding=True).to("cuda")
                hs = model(**enc, output_hidden_states=True).hidden_states
                rows = torch.arange(len(b), device="cuda")
                col = torch.tensor(pos[b] + 1, device="cuda")      # BOS offset
                for L in layers:
                    out[L][b] = hs[L][rows, col].float().cpu().numpy()
        torch.save(dict(kept_rows=keep, dense={L: torch.from_numpy(out[L][keep]) for L in layers}),
                   dst / f"{assay}.pt")
        print(f"[{i}/{len(names)}] {assay} kept {keep.sum()}/{len(keep)}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
