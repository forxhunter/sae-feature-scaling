# Plan for the confirmatory runs and the further re-runs (written before any of them)

This file fixes predictions and decision rules for five runs. It was written after the
results of `audit_round6_outcomes.md` were known and before any run listed here was
started. Earlier dated files are not edited. Every result is reported whatever its
direction. No test is added to the families of the manuscript.

## What had been seen when this was written

- All results of round 6 (`audit6_np_numbers.txt`, `audit6_enz_numbers.txt`,
  `audit_round6_outcomes.md`).
- Neuropeptide repository: the published mean test accuracy at every N from 5 to 1,000 in
  steps of 5, for both layers (`data/cross_validation/layer_*/test_results`). Layer 18
  rises to 92.01 at N = 335 and falls to 90.02 at 1,000; layer 60 is highest at 545
  (92.82) and is 91.65 at 1,000.
- Boltz-1 probing repository: the committed F1 of the raw probe and of the SAE probe for
  every concept at layers 20 and 47 (`decodability/data/sae_explore/layer_sweep_rec1/`),
  the label counts of `concept_label_stats.csv`, and the code. No activation of Boltz-1
  had been computed and no probe fitted.
- interpreTFM repository: the values of its `tests/reproduction/expected.py` (standardized
  and centred probe AUROC of the raw hidden state and of the SAE at six layers). No
  activation of that pipeline had been computed.
- SAFFRON repository: for the committed colorectal features, the shape (2,054 spots of
  the tumour and stroma region, 256 latents), that 110 latents are nonzero in fewer than
  1% of spots and 52 in at most five, that the largest standardized value with the
  published scaler is 45.3, and the in-sample R2 of 0.808 printed in its notebook. No
  cross-validated fit had been run.

## A1. Enzyme function: 20 new splits

Data, labels, classifier and arms are those of `audit6_enz_probe.py`. Splits:
`StratifiedShuffleSplit(test_size=0.2)` with seeds 100 to 119, none of which was used
before. Padded pooling (the pooling of the published script): binary, std, std_clip,
center, none, comb_all, comb_train, comb_train_clip. Residue pooling (the pooling the
published text describes): binary, std, std_clip, center.

Predictions (top-1 in percentage points, AUROC macro one-vs-rest):

| | Prediction | Holds if |
|---|---|---|
| a | Clipping raises top-1 of the standardized magnitudes (padded) | mean of std_clip minus std at least 0.5, and positive in at least 16 of 20 splits |
| b | The AUROC order of binary and magnitudes depends on clipping (padded) | binary above std in at least 16 of 20 splits, and std_clip above binary in at least 16 of 20 |
| c | The lead of the concatenated input comes with its scaler (padded) | mean of comb_all minus std at least 0.5, and mean of comb_train minus std within +/-0.3 |
| d | The top-1 order of the published text does not depend on the scaling (padded) | std, std_clip, center and none each above binary in 20 of 20 splits |
| e | Residue pooling | mean of std_clip minus std at least 1.0; binary above std in AUROC in at least 16 of 20; mean AUROC of std_clip minus binary within +/-0.003 |

Reported without a prediction: top-5, the centred and unscaled arms, comb_train_clip, the
count of rare latents, the largest standardized held-out value.

Inference. The splits share proteins, so counts over splits are descriptive. For each mean
difference a 95% interval is given with the corrected resampled t statistic of Nadeau and
Bengio: standard error = sd * sqrt(1/J + n_test/n_train), J = 20, 19 degrees of freedom.
The five splits of round 6 are not pooled with the new ones.

## A2. Neuropeptide classifiers: further numbers of latents

Folds, ranking, classifier and arms are those of `audit6_np_probe.py`. New values of N on
both layers: 100, 200, 450, 650, 800, 1,500 and 2,000 (stored from round 6: 50, 320, 1,000,
and 540 on layer 60). Published accuracies exist up to N = 1,000.

| | Prediction | Holds if |
|---|---|---|
| a | The published curve of the L1 classifier (layer 18) is reproduced | with the published scaling the mean test accuracy is within 0.5 points of the published mean at each of N = 100, 200, 450, 650, 800, and the value at 800 is at least 1.0 point below the value at 320 |
| b | Under centring the L1 classifier does not decline after N = 320 | the centred mean at each of N = 450, 650, 800, 1,500, 2,000 is not more than 0.5 points below the centred mean at 320 |
| c | The gain from centring grows with N (layer 18) | centred minus standardized is larger at 800 than at 450 and larger at 2,000 than at 800, with at most one decrease between neighbours over the ordered grid 100, 200, 320, 450, 650, 800, 1,000, 1,500, 2,000 |
| d | The Top-k classifier (layer 60) is not sensitive to the scaling | the absolute value of centred minus standardized is at most 0.3 points at each new N; with the stored values, the accuracy at 1,000 is at least 0.5 points below the accuracy at 540 under both scalings |

Primary fits use the published solver settings. As a sensitivity analysis the standardized
and centred fits at N = 800 and 2,000 on layer 18 are repeated with a tolerance of 1e-8 and
at most 50,000 iterations. Reported without a prediction: the clipped and unscaled arms,
and the N with the highest mean accuracy under each scaling.

## B1. Boltz-1 probing, rebuilt from public parts

The study (EvolvereLabs/Boltz-interp, commit 3f99955) standardizes per-residue SAE latents
inside each fold before a logistic regression. Its activations and its MSAs are not public.
The rebuild uses only public material; its authors are not contacted.

1. Sequences: the 486 proteins of `decodability/inputs/common_activation_proteins.txt`,
   from `inputs/swissprot_a5.fasta`.
2. MSAs: the public ColabFold server through the option of the `boltz` package.
3. Activations: `Boltz1` of boltz 2.2.1 with the public checkpoint `boltz1_conf.ckpt`.
   Forward hooks on the `PairformerLayer` modules, found by class name as in
   `steering/boltz_causal/hooks.py`. The single representation (384 values per residue)
   after layers 20 and 47 on the second pass through the trunk (recycle index 1), in
   float32. A pilot of 10 proteins measures time and memory and compares the recycle-1
   activations of a run with one recycling step and of a run with three; if the largest
   absolute difference is below 1e-3 the main run uses one recycling step.
4. SAE codes: checkpoints of `evolve-away/Boltz1-SAEs-L2` for layers 20 and 47, seeds 1
   to 3, with `config.json` and `mean_vector.npy`. Code = Top-k (k = 256 of 2,048) of the
   encoder output of the activation minus the mean vector, following
   `sae_utils.TopKSAE.encode` and `loaders/sae_latent_loader.py`.
5. Labels, with the logic of the label scripts: secondary structure by `pydssp` on the
   AlphaFold DB model (helix, strand, coil; 393 proteins in the committed counts) and the
   12 SwissProt concepts of `concept_label_stats.csv` (99 proteins). The number of
   positive residues per concept is compared with that file.
6. Probe, with the logic of `linear_probe.py` and `benchmark_f1.py`: columns with zero
   variance removed, `GroupKFold(5)` by protein, `StandardScaler` fitted in each fold,
   `LogisticRegression(class_weight="balanced", C=1, solver="lbfgs", max_iter=2000)`,
   out-of-fold probabilities scored by the per-domain F1 with the percentile grid of that
   code.
7. Arms, for the SAE code and for the raw activation: published; the same with held-out
   standardized values clipped to the range of the fitting values of each column; mean
   removed without division; no scaling. Recorded per fold: columns nonzero in fewer than
   1% of the fitting residues, the largest absolute standardized held-out value, the
   number of held-out values outside the fitting range.
8. Negative control: the probe with the published scaling on labels permuted between
   proteins of similar length, for one layer and one seed.

Reproduction criteria, with the published scaling at layer 47: the F1 of the raw probe is
within 0.02 of the committed value for each of helix, strand and coil, and the mean
absolute difference over the 12 SwissProt concepts is at most 0.05. The same differences
are reported for the SAE probe (mean of three seeds) and for layer 20. If the criteria
fail, the run is described as our reconstruction and the arms are still reported.

Predictions (F1 of the SAE probe, std_clip minus std, mean over the three seeds):

| | Prediction | Holds if |
|---|---|---|
| a | Secondary structure | absolute change below 0.005 for each of the three concepts at both layers |
| b | SwissProt concepts | absolute value of the mean change over the 12 concepts below 0.01 at both layers |
| c | Gap between the raw probe and the SAE probe | the mean over the 12 SwissProt concepts of raw minus SAE (committed values at layer 47: 0.318 and 0.303) changes by less than 0.01 when both are clipped |

Reason for predicting no effect: each residue has 256 of 2,048 latents active, so few
latents are rare, and each fold is fitted on more than 35,000 residues. This is the
condition under which the manuscript states that the effect is small. The centred and
unscaled arms are reported without a prediction.

## B2. interpreTFM: one layer re-run

Its six published layers are reported in the ESI from `tests/reproduction/expected.py` as
values of that repository, seen before this plan.

Re-run: CosMx section (public file of `theislab/SpatialCorpus-110M`), Geneformer layer 2
(`layer_1`, 1,152 values), the SAE of that layer from `YunfeiHu/interpreTFM`. The logic of
the repository is re-implemented: the cells and genes of the committed lists, the mean of
the hidden state and of the SAE code over the tokens of each gene, concepts with 5 to 100
panel genes from g:Profiler (GO, Reactome, KEGG), five whole-gene splits with 10% of genes
held out, `probe_prepare` and the logistic regression of `gene_readout.py` (C = 1,
balanced, lbfgs, 3,000 iterations), mean test AUROC over concepts. Arms: standardize
(published), standardize with held-out values clipped to the fitting range before the
projection, center (published), no scaling.

Reproduction criterion, the tolerance of the repository: each of the four published values
(raw 0.681 standardized and 0.684 centred; SAE 0.620 and 0.659) within 0.03. If it fails
the run is described as our reconstruction.

| | Prediction | Holds if |
|---|---|---|
| a | Clipping recovers the loss of the SAE probe | std_clip minus std is at least half of center minus std for the SAE |
| b | The raw hidden state is not affected | absolute value of std_clip minus std below 0.01 for the raw hidden state |

## B3. SAFFRON: committed colorectal features

`notebooks/data/colorectal_tumor.h5ad`: the 256 SAE latents of the 2,054 spots of the
tumour and stroma region and the measure tau used in the notebook. Read-out of
`saffron/omp.py`: orthogonal matching pursuit with 1 to 20 latents and `RidgeCV` (20
penalties from 1e-2 to 1e6) on all latents, `KFold(5, shuffle=True, random_state=0)`, R2
of the pooled out-of-fold predictions. Arms: scaler fitted on all rows before the folds
(published); scaler fitted in each fold; the same with held-out values clipped; mean
removed without division; no scaling. In every arm tau is standardized as published.
Check: the in-sample R2 with two latents printed in the notebook, 0.808.

Prediction: for RidgeCV on all latents, fitting the scaler in each fold changes the
cross-validated R2 by less than 0.02 in absolute value against the published arrangement,
and clipping changes it by less than 0.02 against the scaler fitted in each fold. Reason:
the code is a batch Top-k code, whose nonzero values are not small, the case in which the
manuscript finds little effect of clipping. The planning note of this round stated the
opposite direction for this run; that sentence was written without this reasoning and is
replaced here, before any fit.

## Rules for the text

- An observation of round 6 that was not planned is stated in the abstract or the main
  text only if the corresponding prediction of A1 or A2 holds. If it fails, the main text
  says that it was not confirmed and the ESI gives both runs.
- B1 replaces the sentence that the Boltz-1 pipeline was not re-run, whatever the result.
- The scope sentence (no claim that a conclusion stated in one of the audited works is
  wrong) stays unless a statement in the text of a published work is shown to change.
- Failed predictions are listed with the others in the table of predictions.

Timestamp (UTC): 2026-12-12T04:23:03Z
