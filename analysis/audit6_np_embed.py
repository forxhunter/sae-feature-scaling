"""Max-pooled InterPLM layer-18 codes for the sequences of a published neuropeptide classifier.

Part of the re-run described in outputs/audit_round6_rerun_plan.md. The pipeline that is
re-run is akulikova64/neuropeptide_SAE_project (commit d6c9bc8): ESM-2 650M, hidden state
18, first and last token removed, InterPLM layer-18 code, maximum over the residues of each
sequence. This script reproduces those features for the two training FASTA files of that
repository. Activations are computed in float32, as in that pipeline.

Usage:  gpuq run --mem 10 --ncpu 2 -- python audit6_np_embed.py /path/to/neuropeptide_SAE_project
Output: outputs/audit6_np/maxpool_l18.npy (sequences x 10,240, float32) and ids.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers.utils.import_utils as _iu
from huggingface_hub import hf_hub_download

_iu._torchvision_available = False          # the installed torchvision does not match torch
from transformers import AutoTokenizer, EsmModel  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "audit6_np"
LAYER = 18
TOKENS_PER_BATCH = 12000


def read_fasta(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, list[str]]] = []
    for line in open(path):
        if line.startswith(">"):
            out.append((line[1:].strip().split()[0], []))
        elif line.strip():
            out[-1][1].append(line.strip())
    return [(i, "".join(s)) for i, s in out]


def load_sae(device):
    sd = torch.load(hf_hub_download("Elana/InterPLM-esm2-650m", f"layer_{LAYER}/ae_normalized.pt"),
                    map_location="cpu", weights_only=False)
    return (sd["encoder.weight"].float().to(device), sd["encoder.bias"].float().to(device),
            sd["bias"].float().to(device))


@torch.no_grad()
def pooled_codes(seqs, tok, model, sae, device):
    """Maximum over residues of the SAE code, one row per sequence."""
    W, b_enc, b_dec = sae
    enc = tok(list(seqs), return_tensors="pt", padding=True, add_special_tokens=True).to(device)
    h = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
    out = torch.empty((len(seqs), W.shape[0]), dtype=torch.float32, device=device)
    for i, s in enumerate(seqs):
        x = h[i, 1:len(s) + 1]                      # residues only: no CLS, EOS or padding
        out[i] = torch.relu((x - b_dec) @ W.T + b_enc).max(dim=0).values
    return out.cpu().numpy()


def main() -> None:
    repo = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    d = repo / "data" / "final_training_data"
    pos = read_fasta(d / "combined_l18_positive_final.fasta")
    neg = read_fasta(d / "negative_l18_dataset_final.fasta")
    rows = [(i, s, 1) for i, s in pos] + [(i, s, 0) for i, s in neg]
    print(f"positives {len(pos)}, negatives {len(neg)}", flush=True)

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D", add_pooling_layer=False).to(device).eval()
    sae = load_sae(device)

    # Check that batching with padding gives the same codes as one sequence at a time.
    rng = np.random.default_rng(0)
    pick = [rows[j][1] for j in rng.choice(len(rows), 16, replace=False)]
    together = pooled_codes(pick, tok, model, sae, device)
    alone = np.vstack([pooled_codes([s], tok, model, sae, device) for s in pick])
    print(f"batched against single: largest |difference| {np.abs(together - alone).max():.2e}, "
          f"largest value {alone.max():.3f}", flush=True)

    order = np.argsort([len(r[1]) for r in rows])[::-1]
    X = np.zeros((len(rows), sae[0].shape[0]), dtype=np.float32)
    t0 = time.time()
    k = 0
    while k < len(order):
        L = len(rows[order[k]][1]) + 2
        n = max(1, TOKENS_PER_BATCH // L)
        idx = order[k:k + n]
        X[idx] = pooled_codes([rows[j][1] for j in idx], tok, model, sae, device)
        k += n
        if (k // n) % 200 == 0:
            print(f"{k}/{len(rows)}  {time.time() - t0:.0f} s", flush=True)
    np.save(OUT / "maxpool_l18.npy", X)
    pd.DataFrame({"id": [r[0] for r in rows], "label": [r[2] for r in rows],
                  "length": [len(r[1]) for r in rows]}).to_csv(OUT / "ids.csv", index=False)
    print(f"wrote {X.shape} in {time.time() - t0:.0f} s; share of nonzero entries {float((X > 0).mean()):.4f}",
          flush=True)


if __name__ == "__main__":
    main()
