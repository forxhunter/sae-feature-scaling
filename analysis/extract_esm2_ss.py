#!/usr/bin/env python3
"""ESM-2 650M per-residue activations for the secondary-structure probes (E10 of
outputs/prereg_round4.md).

Data: the NetSurfP-2.0 training set and the CB513 test set as distributed in the Hugging Face
dataset proteinea/secondary_structure_prediction (columns input, dssp3, disorder, cb513_mask).
A residue is kept when its disorder flag is 1 (the structure resolves it) and, in CB513, when
cb513_mask is 1. Sequences longer than 1,022 residues are dropped.

Training proteins: for each draw (seeds 0, 1, 2) the eligible training proteins are permuted
with numpy's default generator; the first 1,000 are the training proteins of that draw (the
sizes 10, 30, 100, 300 and 1,000 are prefixes of this list) and the next 100 are its
validation proteins. All proteins of the three draws and all of CB513 are embedded.

Activations: hidden_states[24] of facebook/esm2_t33_650M_UR50D in float32, without the BOS
and EOS tokens, one row per residue of every embedded protein.

Output (outputs/ss_store/):
  acts_l24.npy      float32 memmap [n_residues, 1280]
  residues.npz      protein (int32 index into proteins.csv), label (int8: H=0, E=1, C=2),
                    valid (bool)
  proteins.csv      index, source (train or cb513), row in the source file, length, start
  draws.json        for each seed, the protein indices of the training list and of validation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers.utils.import_utils as _iu

_iu._torchvision_available = False          # the installed torchvision does not match torch
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoTokenizer, EsmModel  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = "proteinea/secondary_structure_prediction"
MAX_RES = 1022
LAYER = 24
SEEDS = (0, 1, 2)
N_TRAIN, N_VAL = 1000, 100
SIZES = (10, 30, 100, 300, 1000)
LABEL = {"H": 0, "E": 1, "C": 2}


def read(name):
    d = pd.read_csv(hf_hub_download(REPO, name, repo_type="dataset"))
    d["seq"] = d["input"].str.replace(" ", "")
    d["ss"] = d["dssp3"].str.replace(" ", "")
    assert (d.seq.str.len() == d.ss.str.len()).all(), name
    return d


def mask(s):
    return np.array([float(x) for x in s.split()]) == 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", type=Path, default=HERE / "outputs" / "ss_store")
    ap.add_argument("--batch-residues", type=int, default=8000)
    args = ap.parse_args()
    dst = args.dst
    dst.mkdir(parents=True, exist_ok=True)

    tr, te = read("training_hhblits.csv"), read("CB513.csv")
    ok = np.flatnonzero((tr.seq.str.len() <= MAX_RES).values)
    draws, used = {}, set()
    for seed in SEEDS:
        perm = np.random.default_rng(seed).permutation(ok)[:N_TRAIN + N_VAL]
        draws[seed] = perm
        used |= set(perm.tolist())
    used = sorted(used)
    te_ok = np.flatnonzero((te.seq.str.len() <= MAX_RES).values)
    prot = ([("train", int(i), tr.seq[i], tr.ss[i], mask(tr.disorder[i])) for i in used] +
            [("cb513", int(i), te.seq[i], te.ss[i], mask(te.disorder[i]) & mask(te.cb513_mask[i]))
             for i in te_ok])
    index_of = {("train", i): n for n, (src, i, *_rest) in enumerate(prot) if src == "train"}
    lengths = np.array([len(p[2]) for p in prot])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    n_res = int(lengths.sum())
    print(f"proteins {len(prot)} (train {len(used)}, cb513 {len(te_ok)}), residues {n_res:,}", flush=True)

    label = np.full(n_res, -1, np.int8)
    valid = np.zeros(n_res, bool)
    pid = np.zeros(n_res, np.int32)
    for n, (src, i, seq, ss, m) in enumerate(prot):
        s = starts[n]
        assert len(m) == len(seq), (src, i)
        lab = np.array([LABEL.get(c, -1) for c in ss], np.int8)
        label[s:s + len(seq)] = lab
        valid[s:s + len(seq)] = m & (lab >= 0)
        pid[s:s + len(seq)] = n
    np.savez(dst / "residues.npz", protein=pid, label=label, valid=valid)
    pd.DataFrame(dict(index=np.arange(len(prot)), source=[p[0] for p in prot],
                      row=[p[1] for p in prot], length=lengths, start=starts)).to_csv(
        dst / "proteins.csv", index=False)
    json.dump({str(seed): dict(train=[index_of[("train", int(i))] for i in draws[seed][:N_TRAIN]],
                               val=[index_of[("train", int(i))] for i in draws[seed][N_TRAIN:]])
               for seed in SEEDS}, open(dst / "draws.json", "w"))

    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D",
                                     add_pooling_layer=False).eval().cuda()
    acts = np.lib.format.open_memmap(dst / "acts_l24.npy", mode="w+", dtype=np.float32,
                                     shape=(n_res, 1280))
    order = np.argsort(lengths)
    done = 0
    with torch.inference_mode():
        s = 0
        while s < len(order):
            e = s + 1
            while e < len(order) and (e - s + 1) * lengths[order[e]] <= args.batch_residues:
                e += 1
            b = order[s:e]
            enc = tok([prot[j][2] for j in b], return_tensors="pt", padding=True).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
            for r, j in enumerate(b):
                L = lengths[j]
                acts[starts[j]:starts[j] + L] = hs[r, 1:L + 1].cpu().numpy()   # BOS at 0
            done += len(b)
            if (s // 50) != (e // 50):
                print(f"embedded {done}/{len(order)}", flush=True)
            s = e
    acts.flush()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
