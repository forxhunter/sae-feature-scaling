"""Run B1 of outputs/audit_round7_plan.md, step 1: Boltz-1 trunk activations from public material.

The Boltz-1 probing study (EvolvereLabs/Boltz-interp, commit 3f99955) probes the single
representation of the Pairformer trunk. Its activations and MSAs are not public. This script
recomputes the activations for the 486 proteins of its evaluation set with the public
Boltz-1 weights and MSAs from the public ColabFold server.

  inputs   one FASTA file per protein, from the sequences committed by the study
  msa      CCD and weights into a local cache; MSAs and processed inputs (no GPU)
  extract  trunk forward passes with hooks on the PairformerLayer modules (GPU); the
           single representation after the chosen layers and recycles is written per
           protein; the diffusion and confidence modules are not run

Run with the python of the `boltz` environment (boltz 2.2.1).

Usage:
  python audit7_boltz_extract.py inputs /path/to/Boltz-interp
  python audit7_boltz_extract.py msa [--n 10]
  gpuq run --mem 24 --ncpu 3 -- python audit7_boltz_extract.py extract --tag main --recycling 1 --recs 1 [--n 10]
Output: outputs/audit7_boltz/act_<tag>/<protein>/L<layer>_rec<r>.npy and act_<tag>/log.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import time
import types
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs" / "audit7_boltz"
FASTA, WORK, CACHE = OUT / "fasta", OUT / "work", OUT / "cache"
LAYERS = (20, 47)
CCD = "https://huggingface.co/boltz-community/boltz-1/resolve/main/ccd.pkl"
CKPT = "https://huggingface.co/boltz-community/boltz-1/resolve/main/boltz1_conf.ckpt"
MSA_SERVER = "https://api.colabfold.com"


class _Done(Exception):
    """Raised in place of the diffusion sampler: the trunk has finished."""


def read_fasta(path: Path) -> dict[str, str]:
    seqs, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            name = name.split("|")[1] if "|" in name else name
            seqs[name] = ""
        elif name:
            seqs[name] += line.strip()
    return seqs


def ids() -> list[str]:
    return sorted(p.stem for p in FASTA.glob("*.fasta"))


def cmd_inputs(repo: Path) -> None:
    d = repo / "decodability" / "inputs"
    seqs = read_fasta(d / "swissprot_a5.fasta")
    want = [l.strip() for l in (d / "common_activation_proteins.txt").read_text().splitlines() if l.strip()]
    FASTA.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in want:
        (FASTA / f"{pid}.fasta").write_text(f">A|protein\n{seqs[pid]}\n")
        rows.append((pid, len(seqs[pid])))
    with (OUT / "proteins.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("protein", "length")] + sorted(rows))
    print(f"wrote {len(rows)} FASTA files; residues {sum(n for _, n in rows)}; longest {max(n for _, n in rows)}")


def cmd_msa(n: int | None) -> None:
    from boltz.main import process_inputs

    CACHE.mkdir(parents=True, exist_ok=True)
    for url, name in ((CCD, "ccd.pkl"), (CKPT, "boltz1_conf.ckpt")):
        if not (CACHE / name).exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(url, str(CACHE / name))
    paths = [FASTA / f"{p}.fasta" for p in ids()][:n]
    for attempt in range(4):
        # The server sometimes answers a download with a JSON error; boltz keeps that file and
        # fails on it again, so files that are not gzip archives are removed before each pass.
        for tar in (WORK / "msa").glob("*_tmp_env/out.tar.gz"):
            if tar.read_bytes()[:2] != b"\x1f\x8b":
                print("removing a download that is not an archive:", tar.parent.name, flush=True)
                tar.unlink()
        process_inputs(data=paths, out_dir=WORK, ccd_path=CACHE / "ccd.pkl", mol_dir=CACHE / "mols",
                       msa_server_url=MSA_SERVER, msa_pairing_strategy="greedy", use_msa_server=True,
                       boltz2=False, preprocessing_threads=1, max_msa_seqs=8192)
        done = {q.stem for q in (WORK / "processed" / "records").glob("*.json")}
        missing = [q.stem for q in paths if q.stem not in done]
        print(f"pass {attempt}: processed records {len(done)}, missing {len(missing)} {missing[:10]}", flush=True)
        if not missing:
            break
        time.sleep(120)


def cmd_extract(tag: str, recycling: int, recs: tuple[int, ...], n: int | None, cap: float | None = None,
                max_msa: int | None = None) -> None:
    import torch
    from boltz.data import const
    from boltz.data.module.inference import BoltzInferenceDataModule
    from boltz.data.types import Manifest, Record
    from boltz.main import BoltzDiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgs
    from boltz.model.models.boltz1 import Boltz1
    from pytorch_lightning import Trainer, seed_everything

    seed_everything(0)
    if max_msa is not None:
        # The featurizer keeps the first const.max_msa_seqs rows of the stored MSA. The Boltz-1
        # releases v0.3.0 to v1.0.0 read at most 4,096 sequences per MSA (process_inputs,
        # max_msa_seqs); boltz 2.2.1 stores 8,192. Set before the data loader starts its workers.
        const.max_msa_seqs = max_msa
    if cap is not None:
        # The process cannot take more GPU memory than its reservation in the queue.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / total))
    act = OUT / f"act_{tag}"
    act.mkdir(parents=True, exist_ok=True)
    want = ids()[:n]
    todo = {p for p in want if not all((act / p / f"L{L}_rec{r}.npy").exists() for L in LAYERS for r in recs)}
    # Records are read one by one so that proteins already processed can be extracted while
    # the MSA step, which writes the manifest only at the end of a pass, is still running.
    have = {q.stem: q for q in (WORK / "processed" / "records").glob("*.json")}
    lengths = dict(csv.reader((OUT / "proteins.csv").open()))
    # Shortest first, so that a protein that does not fit is met after those that do.
    order = sorted((p for p in want if p in todo and p in have), key=lambda p: (int(lengths[p]), p))
    manifest = Manifest([Record.load(have[p]) for p in order])
    print(f"proteins wanted {len(want)}, to do {len(todo)}, with processed input {len(manifest.records)}", flush=True)
    if not manifest.records:
        return

    model = Boltz1.load_from_checkpoint(
        CACHE / "boltz1_conf.ckpt", strict=True, map_location="cpu", ema=False, use_kernels=False,
        predict_args=dict(recycling_steps=recycling, sampling_steps=10, diffusion_samples=1, max_parallel_samples=1,
                          write_confidence_summary=False, write_full_pae=False, write_full_pde=False),
        diffusion_process_args=asdict(BoltzDiffusionParams()), pairformer_args=asdict(PairformerArgs()),
        msa_args=asdict(MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=False)),
        steering_args=asdict(BoltzSteeringParams()))
    model.eval()

    trunk = [m for name, m in model.named_modules()
             if type(m).__name__ == "PairformerLayer" and name.startswith("pairformer_module.")]
    every = [name for name, m in model.named_modules() if type(m).__name__ == "PairformerLayer"]
    print(f"PairformerLayer modules: {len(every)} in the model, {len(trunk)} in the trunk", flush=True)
    assert len(trunk) == 48, len(trunk)
    state = dict(rec=-1, store={})

    def count_pass(_m, _inp):
        state["rec"] += 1

    def keep(layer):
        def hook(_m, _inp, out):
            if state["rec"] in recs:
                state["store"][(layer, state["rec"])] = out[0][0].detach().float().cpu().numpy()
        return hook

    trunk[0].register_forward_pre_hook(count_pass)
    for L in LAYERS:
        trunk[L].register_forward_hook(keep(L))

    def no_sampling(*_a, **_k):
        raise _Done

    model.structure_module.sample = no_sampling
    log = (act / "log.csv").open("a", newline="")
    writer = csv.writer(log)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        pid = batch["record"][0].id
        state["rec"], state["store"] = -1, {}
        # Tensors of a forward pass that ran out of memory stay referenced by the frames of the
        # caught exception until they are collected; without this the next protein starts with
        # that memory still taken.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            self(batch, recycling_steps=recycling, num_sampling_steps=10, diffusion_samples=1,
                 max_parallel_samples=1, run_confidence_sequentially=True)
        except _Done:
            pass
        except RuntimeError as e:
            if "out of memory" not in str(e):
                raise
            print(pid, lengths.get(pid), "out of memory:", " ".join(str(e).split())[:260],
                  f"| peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            torch.cuda.empty_cache()
            writer.writerow([pid, lengths.get(pid), "out of memory", "", "", "", int(batch["msa"].shape[1])])
            log.flush()
            return {"exception": True}
        n_tok = {a.shape[0] for a in state["store"].values()}
        ok = len(state["store"]) == len(LAYERS) * len(recs) and n_tok == {int(lengths[pid])}
        if ok:
            (act / pid).mkdir(exist_ok=True)
            for (L, r), a in state["store"].items():
                np.save(act / pid / f"L{L}_rec{r}.npy", a.astype(np.float32))
        writer.writerow([pid, lengths.get(pid), "ok" if ok else f"shape mismatch {sorted(n_tok)}", state["rec"] + 1,
                         round(time.time() - t0, 1), round(torch.cuda.max_memory_allocated() / 2**30, 2),
                         int(batch["msa"].shape[1])])
        log.flush()
        print(pid, lengths.get(pid), "ok" if ok else "FAILED", f"{time.time() - t0:.1f} s", flush=True)
        return {"exception": True}

    model.predict_step = types.MethodType(predict_step, model)
    data = BoltzInferenceDataModule(manifest=manifest, target_dir=WORK / "processed" / "structures",
                                    msa_dir=WORK / "processed" / "msa", num_workers=2, constraints_dir=None)
    Trainer(default_root_dir=str(act), accelerator="gpu", devices=1, precision=32, logger=False,
            enable_checkpointing=False).predict(model, datamodule=data, return_predictions=False)
    log.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inputs", "msa", "extract"))
    ap.add_argument("repo", nargs="?")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--recycling", type=int, default=1)
    ap.add_argument("--recs", default="1")
    ap.add_argument("--cap", type=float, default=None, help="GPU memory limit of the process in GiB")
    ap.add_argument("--max-msa", type=int, default=None, help="largest number of MSA sequences given to the model")
    a = ap.parse_args()
    if a.cmd == "inputs":
        cmd_inputs(Path(a.repo))
    elif a.cmd == "msa":
        cmd_msa(a.n)
    else:
        cmd_extract(a.tag, a.recycling, tuple(int(r) for r in a.recs.split(",")), a.n, a.cap, a.max_msa)


if __name__ == "__main__":
    main()
