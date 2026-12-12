"""Mean-pooled ESMC-6B layer-60 SAE codes for the rebuilt enzyme data set.

Run A of outputs/audit_round6_stage3.md. The published `poc/extract_microbial_sae.py`
(YueHuLab/esmc-sae-enzyme-function, commit 3438608) feeds batches of eight proteins in file
order and averages the SAE code over all token positions of the padded batch, including
the start, end and padding tokens. Pooling "padded" follows that. Pooling "residues"
averages over the residues of each protein only.

Usage:  gpuq run --mem 20 --ncpu 2 -- python audit6_enz_embed.py
Output: outputs/audit6_enz/weights_padded.npy, weights_residues.npy (proteins x 16,384), meta.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract_dense_l60 import build_model, load_sae

OUT = Path(__file__).resolve().parent / "outputs" / "audit6_enz"
BATCH = 8


def main() -> None:
    with open(OUT / "microbial_enzymes_5k.tsv") as fh:
        header = fh.readline().strip().split("\t")
        a, s, e = header.index("Entry"), header.index("Sequence"), header.index("EC number")
        rows = [ln.strip().split("\t") for ln in fh]
    rows = [r for r in rows if len(r) > max(a, s, e)]
    accs, seqs, ecs = [r[a] for r in rows], [r[s] for r in rows], [r[e] for r in rows]
    pd.DataFrame(dict(acc=accs, ec=ecs, length=[len(x) for x in seqs])).to_csv(OUT / "meta.csv", index=False)

    device = torch.device("cuda:0")
    model = build_model(device, torch.bfloat16)
    sae = load_sae(device, torch.bfloat16)
    d = sae.config.codebook_dim
    padded = np.zeros((len(seqs), d), dtype=np.float32)
    residues = np.zeros((len(seqs), d), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(seqs), BATCH):
            batch = seqs[i:i + BATCH]
            hs60 = model(model._tokenize(batch).to(device)).hidden_states[59]
            for j, seq in enumerate(batch):
                code = sae(hs60[j]).float()                       # all token positions of the padded row
                padded[i + j] = code.mean(dim=0).cpu().numpy()
                residues[i + j] = code[1:1 + len(seq)].mean(dim=0).cpu().numpy()
            if (i // BATCH) % 100 == 0:
                print(f"{i}/{len(seqs)}  {time.time() - t0:.0f} s  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                      flush=True)
    np.save(OUT / "weights_padded.npy", padded)
    np.save(OUT / "weights_residues.npy", residues)
    print(f"wrote {padded.shape} in {time.time() - t0:.0f} s; nonzero share padded {float((padded > 0).mean()):.4f}, "
          f"residues {float((residues > 0).mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
