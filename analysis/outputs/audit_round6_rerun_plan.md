# Plan for the re-run that follows the wider audit (written before the re-run)

What had been seen when this was written. The five batches of the audit had been read
and every pipeline classified as standardizing SAE latents had been checked a second time
in its code. No activation of any audited pipeline had been computed and no probe of any
audited pipeline had been fitted.

State of the audit. One pipeline meets the definition of exposed in
`audit_round6_protocol.md`: the Boltz-1 probing study (EvolvereLabs/Boltz-interp, commit
3f99955), which standardizes per-residue SAE latents inside each fold before a logistic
regression and does not bound held-out values. Its per-residue activations are in private
storage with credentials issued on request, and the repository holds no code that extracts
them, so the read-out cannot be re-run from public material. This is the reason stated in
the manuscript; the authors were not contacted.

Departure from the protocol. The protocol prescribes a re-run for exposed pipelines only.
One pipeline that standardizes pooled latents is re-run in addition, because it uses the
two SAE releases evaluated in the manuscript and its data, folds and per-fold results are
public: the neuropeptide classifier of akulikova64/neuropeptide_SAE_project (commit
d6c9bc8). It max-pools the InterPLM layer-18 code of ESM-2 650M over each sequence, ranks
the 10,240 latents by the F1 of a one-latent threshold classifier, and fits
`StandardScaler` followed by `LogisticRegression` (lbfgs, C = 1, 3,000 iterations) on the
top N latents, in ten predefined folds of 69,098 sequences. The same pipeline on the
ESMC-6B layer-60 code is compared with it in that work (92.8% against 92.0% test
accuracy, 540 and 320 latents).

Stage 1, layer 18.
- Features: ESM-2 650M (Hugging Face `facebook/esm2_t33_650M_UR50D`), hidden state 18 in
  float32, first and last token removed, InterPLM layer-18 weights `ae_normalized.pt`,
  code = ReLU(W (x - b_dec) + b_enc), maximum over residues.
- Folds: the published fold files. Ranking: recomputed for each held-out fold from the
  other nine with the published thresholds (0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.8; strict
  inequality; ties in F1 by latent index).
- Models: fitted on the nine folds and tested on the held-out fold, at N = 50, 320 and
  1,000 and at the N with the highest published validation accuracy of that fold.
- Reproduction check: the arm with the published scaling is compared with the published
  test accuracy of the same fold and N (`data/cross_validation/layer_18/test_results`).
  The re-run counts as a reproduction if the mean absolute difference over folds at
  N = 320 is at most 0.5 percentage points. If it is larger the difference is reported
  and the arms below are still given, described as our reconstruction.
- Arms: published scaling; the same with held-out standardized values clipped to the
  range of the fitting values; centring without division; no scaling.
- Recorded: test accuracy and AUROC per fold, N and arm; for the selected latents and for
  all 10,240, the number that are nonzero in fewer than 1% of the fitting sequences and
  in at most ten of them; the share of held-out values above the fitting maximum.
- Prediction: clipping changes the mean test accuracy at N = 320 by less than 0.1
  percentage points, because the latents are pooled over the sequence and selected by
  their F1 against the label, which should leave few rare columns.

Stage 2, layer 60 (ESMC-6B). Run only if clipping or centring changes the mean test
accuracy of stage 1 at N = 320 by more than 0.2 percentage points, the size that would
matter against the published difference of 0.78 points between the two classifiers.
Otherwise it is not run and the text says so.

The result is reported whatever its direction. No test is added to the families of the
manuscript.

Timestamp (UTC): 2026-12-11T16:53:53Z
