#!/usr/bin/env python3
"""Transfer diagnostics for the pretrained layer-60 SAE on the study libraries.

Supplies the descriptors the handoff listed as missing: reconstruction error,
activation density, active-feature count, and dead-feature frequency. The SAE was
trained elsewhere and is applied unchanged here, so these numbers characterise
transfer to the evaluation libraries. No test label is involved.

Two parts:

* **Library statistics**, read straight from the feature stores on CPU. Active
  features per variant, dead features, and how concentrated feature usage is.
* **Reconstruction**, which needs the layer-60 hidden states and the SAE decoder.
  Recomputing those for every variant would repeat the original extraction, so it
  is measured over all residues of each parent sequence, which is the same
  activation distribution the encoder sees.

Output: outputs/sae_diagnostics_library.csv, outputs/sae_diagnostics_reconstruction.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/mnt/storage/2026_Multi")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

MAX_LEN = 1024


def library_stats(datasets, stores_dir, out_dir):
    rows = []
    for ds in datasets:
        store = torch.load(stores_dir / f"{ds}__sae_pos.pt", map_location="cpu", weights_only=False)
        A = store["embeddings"]
        active = (A != 0)
        per_variant = active.sum(dim=1).float()
        used = active.any(dim=0)
        usage = active.sum(dim=0).numpy()
        nz = A[active].float()
        rows.append(dict(
            dataset=ds, n_variants=A.shape[0], dictionary_size=A.shape[1],
            mean_active_per_variant=float(per_variant.mean()),
            min_active_per_variant=int(per_variant.min()),
            max_active_per_variant=int(per_variant.max()),
            activation_density=float(per_variant.mean() / A.shape[1]),
            n_features_ever_active=int(used.sum()),
            dead_feature_fraction=float(1.0 - used.float().mean()),
            usage_gini=float(gini(usage)),
            top1pct_usage_share=float(
                np.sort(usage)[::-1][: max(1, A.shape[1] // 100)].sum() / max(1, usage.sum())
            ),
            mean_nonzero_activation=float(nz.mean()),
            max_activation=float(nz.max()),
        ))
        print(f"[{ds}] active/variant={rows[-1]['mean_active_per_variant']:.1f} "
              f"dead={rows[-1]['dead_feature_fraction']:.1%}", flush=True)
        del store, A, active
    out = out_dir / "sae_diagnostics_library.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[saved] {out}", flush=True)


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() <= 0:
        return float("nan")
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def reconstruction(datasets, manifest_dir, out_dir, device, dtype, n_variants=300):
    from compute_plm_plausibility import load_weights_with_head
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    from peer_embedding_benchmark.esmc_sae import load_sae_layer

    from multi_objective_pipeline import SAE6B_LAYER60_DIR

    sae_dir = Path(SAE6B_LAYER60_DIR)
    if not sae_dir.exists():
        sae_dir = ROOT / "models/sae6b-layer60"

    tok = get_esmc_model_tokenizers()
    model = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False).eval()
    load_weights_with_head(model, ROOT / "models/esmc6b")
    model.to(device=device, dtype=dtype)
    sae = load_sae_layer(sae_dir, layer=60, device=device, dtype=dtype)

    rows = []
    variant_rows = []
    for ds in datasets:
        man = pd.read_csv(manifest_dir / f"{ds}.csv")
        parent = str(man.loc[man["split"] == "wt", "sequence"].iloc[0])[:MAX_LEN]

        # Reconstruction on a sample of variants, not only the parent, so the
        # figure carries an interval rather than resting on one sequence.
        var = man[man["split"] != "wt"].reset_index(drop=True)
        take = np.linspace(0, len(var) - 1, min(n_variants, len(var))).astype(int)
        per_variant = []
        all_x, all_rec = [], []
        for start in range(0, len(take), 8):
            chunk = take[start : start + 8]
            seqs = [str(var.sequence[i])[:MAX_LEN] for i in chunk]
            poss = [int(var.position[i]) for i in chunk]
            toks = model._tokenize(seqs).to(device)
            with torch.inference_mode():
                o = model(toks)
                hs = o.hidden_states[59]
                rows60 = hs[torch.arange(len(chunk), device=device),
                            torch.tensor([p + 1 for p in poss], device=device)]
                x = rows60.float()
                x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
                codes = sae(rows60.to(dtype)).float()
                rec = decode(sae, codes.to(dtype)).float()
            # Each token is already zero-mean across the hidden dimension after the
            # encoder's normalization, so its squared norm is its variance times
            # d_model. Dividing by that gives a per-variant fraction of variance
            # explained. Centring on the batch mean instead would make the
            # denominator depend on which variants happened to share a batch.
            per_variant.extend(
                (1 - (x - rec).pow(2).sum(dim=1) / x.pow(2).sum(dim=1)).cpu().tolist()
            )
            all_x.append(x.cpu())
            all_rec.append(rec.cpu())
            del o, hs, rows60, codes, rec
        pv = np.array(per_variant, dtype=float)

        # Two different questions, and they must not be conflated. The per-token
        # figure asks how much of each variant's own representation survives the
        # encoding. The across-variant figure asks how much of the variation
        # *between* variants survives, which is the quantity a predictor actually
        # uses: a component shared by every variant carries no information about
        # which variant is better.
        X = torch.cat(all_x)
        R = torch.cat(all_rec)
        resid = (X - R).pow(2).sum()
        centred = (X - X.mean(dim=0, keepdim=True)).pow(2).sum()
        across = float(1 - resid / centred)
        # Share of the representation's energy that varies between variants at all.
        # tab:sae prints it ("Varying"); it was computed once and never released, so it
        # had no source a check could read.
        varying = float(centred / X.pow(2).sum())

        variant_rows.append(dict(
            dataset=ds, n_variants_sampled=len(pv),
            per_variant_energy_explained_mean=float(pv.mean()),
            per_variant_energy_explained_sd=float(pv.std(ddof=1)),
            per_variant_energy_explained_p2_5=float(np.quantile(pv, 0.025)),
            per_variant_energy_explained_p97_5=float(np.quantile(pv, 0.975)),
            across_variant_variance_explained=across,
            varying_energy_share=varying,
        ))
        print(f"[{ds}] variants sampled={len(pv)} per-variant energy explained="
              f"{pv.mean():.3f} (95% range {np.quantile(pv, 0.025):.3f}"
              f"-{np.quantile(pv, 0.975):.3f}); across-variant variance explained="
              f"{across:.3f}", flush=True)
        del all_x, all_rec, X, R
        torch.cuda.empty_cache()

        tokens = model._tokenize([parent]).to(device)
        with torch.inference_mode():
            out = model(tokens)
            h = out.hidden_states[59][0, 1 : 1 + len(parent)].float()
            codes = sae(h.to(dtype)).float()
            recon = decode(sae, codes.to(dtype)).float()
        # The encoder z-scores each token across the hidden dimension before
        # encoding, and the decoder reconstructs that normalized vector, so error
        # is measured against the same target rather than the raw hidden state.
        h = (h - h.mean(dim=-1, keepdim=True)) / (h.std(dim=-1, keepdim=True) + 1e-5)
        err = (h - recon).pow(2).sum(dim=1)
        denom = h.pow(2).sum(dim=1)
        centred = (h - h.mean(dim=0, keepdim=True)).pow(2).sum(dim=1)
        rows.append(dict(
            dataset=ds, n_residues=len(parent),
            mean_relative_l2=float((err / denom).mean().sqrt()),
            fraction_variance_unexplained=float(err.sum() / centred.sum()),
            fraction_variance_explained=float(1 - err.sum() / centred.sum()),
            mean_active_per_residue=float((codes != 0).sum(dim=1).float().mean()),
            mean_hidden_norm=float(h.norm(dim=1).mean()),
            mean_residual_norm=float((h - recon).norm(dim=1).mean()),
        ))
        print(f"[{ds}] variance explained={rows[-1]['fraction_variance_explained']:.3f} "
              f"rel L2={rows[-1]['mean_relative_l2']:.3f}", flush=True)
        del out, h, codes, recon
        torch.cuda.empty_cache()
    outp = out_dir / "sae_diagnostics_reconstruction.csv"
    pd.DataFrame(rows).to_csv(outp, index=False)
    outv = out_dir / "sae_diagnostics_reconstruction_variants.csv"
    pd.DataFrame(variant_rows).to_csv(outv, index=False)
    print(f"[saved] {outp} and {outv}", flush=True)


def decode(sae, codes: torch.Tensor) -> torch.Tensor:
    """Inverse of ESMCSAELayer.forward: codes @ W_dec + b_dec."""
    W = sae.W_dec
    if W.shape[0] != codes.shape[-1]:
        W = W.T
    return codes @ W + sae.b_dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["oxda", "kras", "pten", "rbd"])
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "outputs/part2/manifests")
    ap.add_argument("--stores-dir", type=Path, default=ROOT / "outputs/part2/stores")
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-reconstruction", action="store_true")
    ap.add_argument("--n-variants", type=int, default=300)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    library_stats(args.datasets, args.stores_dir, args.out_dir)
    if not args.skip_reconstruction:
        reconstruction(args.datasets, args.manifest_dir, args.out_dir,
                       torch.device(args.device), torch.float16, args.n_variants)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
