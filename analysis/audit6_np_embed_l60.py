"""Max-pooled ESMC-6B layer-60 SAE codes for the sequences of a published neuropeptide classifier.

Stage 2 of the re-run (outputs/audit_round6_rerun_stage2.md). The published pipeline is
`src/python/biohub_layer_60/` of akulikova64/neuropeptide_SAE_project (commit d6c9bc8):
ESMC-6B at revision 45b0fa5d, the layer-60 SAE of biohub/ESMC-6B-sae-k64-codebook16384 at
revision 95670cd7, bfloat16, special tokens removed, maximum of each latent over the
residues of a sequence. This script applies the same weights with the forward pass used
for the manuscript (extract_dense_l60.py).

Usage:  gpuq run --mem 20 --ncpu 2 -- python audit6_np_embed_l60.py /path/to/neuropeptide_SAE_project
Output: outputs/audit6_np/maxpool_l60.npy (sequences x 16,384, float32); rows as in ids.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit6_np_embed import OUT, read_fasta
from extract_dense_l60 import build_model, load_sae

TOKENS_PER_BATCH = 4000


@torch.inference_mode()
def pooled_codes(seqs, model, sae, device):
    inputs = model._tokenize(list(seqs)).to(device)
    hs60 = model(inputs).hidden_states[59]
    out = torch.empty((len(seqs), sae.config.codebook_dim), dtype=torch.float32, device=device)
    for i, s in enumerate(seqs):
        out[i] = sae(hs60[i, 1:1 + len(s)]).float().max(dim=0).values   # residues only
    return out.cpu().numpy()


def main() -> None:
    repo = Path(sys.argv[1])
    d = repo / "data" / "final_training_data"
    rows = read_fasta(d / "combined_l18_positive_final.fasta") + read_fasta(d / "negative_l18_dataset_final.fasta")
    ids = pd.read_csv(OUT / "ids.csv")
    assert [r[0] for r in rows] == ids["id"].astype(str).tolist()

    device = torch.device("cuda:0")
    model = build_model(device, torch.bfloat16)
    sae = load_sae(device, torch.bfloat16)

    # Batching with padding against one sequence at a time: the top-k cut can swap latents
    # that are close to tied, so the check is on the pooled values, not on exact equality.
    rng = np.random.default_rng(0)
    pick = [rows[j][1] for j in rng.choice(len(rows), 12, replace=False)]
    together = pooled_codes(pick, model, sae, device)
    alone = np.vstack([pooled_codes([s], model, sae, device) for s in pick])
    both = (together > 0) & (alone > 0)
    print(f"batched against single: active in both {int(both.sum())}, in one only {int(((together > 0) ^ (alone > 0)).sum())}; "
          f"largest |difference| where both {np.abs(together - alone)[both].max():.3f}; largest value {alone.max():.2f}",
          flush=True)

    order = np.argsort([len(r[1]) for r in rows])[::-1]
    X = np.zeros((len(rows), sae.config.codebook_dim), dtype=np.float32)
    t0, k, nb = time.time(), 0, 0
    while k < len(order):
        n = max(1, TOKENS_PER_BATCH // (len(rows[order[k]][1]) + 2))
        idx = order[k:k + n]
        X[idx] = pooled_codes([rows[j][1] for j in idx], model, sae, device)
        k += n
        nb += 1
        if nb % 200 == 0:
            print(f"{k}/{len(rows)}  {time.time() - t0:.0f} s  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
    np.save(OUT / "maxpool_l60.npy", X)
    print(f"wrote {X.shape} in {time.time() - t0:.0f} s; share of nonzero entries {float((X > 0).mean()):.4f}; "
          f"latents never active {int((X.max(0) <= 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
