#!/usr/bin/env python3
"""Masked-marginal PLM plausibility for every variant in the v14 libraries.

Replaces the constant placeholder in ``sae_featureboost.py``. For each distinct
mutated residue p of a library, the parent token at p is replaced by the mask
token, one ESMC-6B forward pass is run, and the log-softmax over the amino-acid
vocabulary at that position is stored. The plausibility penalty for a variant
with substitution ``wt p mut`` is then the masked negative log-likelihood

    L_PLM(x) = -log P(mut | x_parent with position p masked).

Because every library member is a single substitution of the same parent, one
forward pass per distinct position scores every variant at that position, so the
whole study costs 1,127 forward passes rather than one per variant.

The 1,024-token truncation matches ``scripts/extract_part2_posresolved.py`` so
that the plausibility term and the stored representations describe the same
input window.

Output: outputs/plm_plausibility__{dataset}.csv with columns
mutant, position, wt_aa, mut_aa, nll_mut, nll_wt, llr.
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/storage/2026_Multi")
sys.path.insert(0, str(ROOT))

MAX_LEN = 1024
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def load_weights_with_head(model, weights_dir: Path) -> None:
    """Load the local ESMC-6B shards including the masked-LM head.

    The shared loader in ``multi_objective_pipeline`` deliberately leaves the
    head unloaded, because embedding extraction does not need it. Masked-marginal
    scoring does, so the head is mapped here: the checkpoint calls it
    ``lm_head`` while the ``esm`` package calls it ``sequence_head``, and the two
    have identical shapes. Loading is strict in both directions, so a silently
    randomly initialised head cannot slip through.
    """
    from safetensors.torch import load_file

    shards = sorted(Path(weights_dir).glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no ESMC-6B shards in {weights_dir}")
    state = {}
    for shard in shards:
        for key, tensor in load_file(str(shard)).items():
            if key.startswith("esmc."):
                key = key[len("esmc.") :]
            elif key.startswith("lm_head."):
                key = "sequence_head." + key[len("lm_head.") :]
            state[key] = tensor
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(
            f"ESMC-6B did not load cleanly: missing={res.missing_keys[:8]} "
            f"unexpected={res.unexpected_keys[:8]}"
        )
    n_tensors = len(state)
    # The merged shards are a second full copy of a 24 GB checkpoint, held
    # alongside the model's own parameters. Releasing it here rather than at
    # function exit keeps peak host memory near 24 GB instead of 48 GB, which
    # matters when anything else is running on the machine.
    state.clear()
    del state
    gc.collect()
    print(f"[weights] loaded {n_tensors} tensors from {len(shards)} shards", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["oxda", "kras", "pten", "rbd"])
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/part2/manifests")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "models/esmc6b")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    tok = get_esmc_model_tokenizers()
    model = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False).eval()
    load_weights_with_head(model, args.weights_dir)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    model.to(device=device, dtype=dtype)

    mask_id = tok.mask_token_id
    aa_ids = {aa: tok.convert_tokens_to_ids(aa) for aa in AMINO_ACIDS}
    missing = [aa for aa, i in aa_ids.items() if i is None]
    if missing:
        raise RuntimeError(f"tokenizer has no id for {missing}")
    # The local copy of config.json was edited to record mask_token_id 31, but 31
    # is the chain-break token in both the esm tokenizer and the bundled
    # tokenizer_config. The released config at repo revision 45b0fa5d records 32,
    # and the cached canonical blob differs from the local file on that line alone,
    # so this is a local edit rather than an upstream defect. The tokenizer is
    # authoritative; the WT-recovery diagnostic below confirms that masking with
    # this id produces a functioning masked language model.
    if tok.convert_ids_to_tokens(mask_id) != "<mask>":
        raise RuntimeError(f"mask id {mask_id} is not <mask>")
    aa_id_tensor = torch.tensor([aa_ids[a] for a in AMINO_ACIDS])
    print(f"[setup] mask_token_id={mask_id} device={device} dtype={dtype}", flush=True)

    for ds in args.datasets:
        man = pd.read_csv(args.manifest_dir / f"{ds}.csv")
        parent = str(man.loc[man["split"] == "wt", "sequence"].iloc[0])[:MAX_LEN]
        var = man[man["split"] != "wt"].reset_index(drop=True)
        positions = sorted(int(p) for p in var["position"].unique())
        if positions and max(positions) >= len(parent):
            raise RuntimeError(f"{ds}: mutated position beyond the {MAX_LEN}-token window")

        base_tokens = model._tokenize([parent])[0]  # [T], BOS prepended
        logprob_at = {}
        for start in range(0, len(positions), args.batch_size):
            chunk = positions[start : start + args.batch_size]
            batch = base_tokens.unsqueeze(0).repeat(len(chunk), 1).clone()
            for row, p in enumerate(chunk):
                batch[row, p + 1] = mask_id  # BOS offset, matches the extractor
            with torch.inference_mode():
                logits = model(batch.to(device)).sequence_logits.float()
            for row, p in enumerate(chunk):
                logprob_at[p] = torch.log_softmax(logits[row, p + 1], dim=-1).cpu()
            del logits
            if start % (args.batch_size * 25) == 0:
                torch.cuda.empty_cache()
                print(f"  [{ds}] {start + len(chunk)}/{len(positions)} positions", flush=True)

        rows = []
        for rec in var.itertuples(index=False):
            p = int(rec.position)
            lp = logprob_at[p]
            nll_mut = -float(lp[aa_ids[rec.mut_aa]])
            nll_wt = -float(lp[aa_ids[rec.wt_aa]])
            rows.append(
                dict(
                    mutant=rec.mutant,
                    position=p,
                    wt_aa=rec.wt_aa,
                    mut_aa=rec.mut_aa,
                    nll_mut=nll_mut,
                    nll_wt=nll_wt,
                    llr=nll_wt - nll_mut,
                )
            )
        # Diagnostic: how often the masked model recovers the parent residue,
        # restricted to the 20 standard amino acids. Chance is 1/20 = 5%.
        recovered = 0
        for p in positions:
            pred = AMINO_ACIDS[int(logprob_at[p][aa_id_tensor].argmax())]
            recovered += int(pred == parent[p])
        rate = recovered / len(positions)
        print(f"[{ds}] masked WT recovery {recovered}/{len(positions)} = {rate:.1%}", flush=True)
        if rate < 0.20:
            # Low recovery indicates a high-entropy region, not a broken mask. RBD
            # sits at 9% here; diagnose_rbd_context.py shows the same rate for the
            # full 1,273-residue spike and for the isolated domain, so it is a
            # property of the region rather than of the input window. The masking
            # itself is confirmed by the other libraries, which reach 54--99%.
            print(f"[{ds}] WARNING: recovery is near chance; treat the plausibility "
                  f"term as low-information for this library", flush=True)

        out = args.out_dir / f"plm_plausibility__{ds}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[saved] {out} ({len(rows)} variants, {len(positions)} positions)", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
