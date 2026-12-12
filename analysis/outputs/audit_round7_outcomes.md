# Outcomes of the second audit stage (round 7)

Written after the runs. Four files were written before the steps they describe and are
unchanged: the plan with all predictions (`audit_round7_plan.md`), the addendum to the
reading protocol (`audit_round7_protocol_addendum.md`), the note that fixes the
settings of the Boltz-1 rebuild (`audit_round7_boltz_note.md`) and the note with the
prediction for the low-N probes with every column clipped
(`audit_round7_lown_note.md`). Numbers are in
`audit7_numbers.txt` (runs) and `audit_round7_numbers.txt` (reading), with one record per
work in `audit_round7_records.csv` and one row per prediction in `audit7_predictions.csv`.

## Reading of the rest of the frame (stage C)

- The 222 works of the frame that the first stage had not read were read in full text in
  twelve batches by automated readers that followed the brief of the first stage.
- 203 entries have a record: 180 without an SAE or transcoder in the full text, 15 whose
  full text was not obtained from two sources, one further version of another entry, and
  seven distinct works that use an SAE.
- One batch of 19 entries has no record. Its reader was stopped by a safeguard of the
  language-model service before it wrote its results. The batch was not read again.
  The final report of one other batch was stopped in the same
  way after its results file had been written; that file is used as written.
- The seven works all concern protein or nucleic-acid models. Six fit no supervised
  read-out on SAE latents. One (antifreeze peptides) fits a logistic regression on ten
  standardized features, one of them a mean-pooled SAE latent. Its fitting code is not
  public. Its data package (zenodo.org/records/21269941) was read in the second reading,
  which the addendum assigns to the author's assistant: the latent is
  nonzero in 689 of 719 peptides, and its largest standardized value is 8.8.
- No pipeline with public read-out code was added, so the rule of the addendum required
  no further re-run. Whole frame: 46 distinct works use an SAE on a protein or
  nucleic-acid model; 22 without a supervised read-out, 19 with one, 5 undecided; 12 with
  public read-out code, of which 4 standardize; 5 of 14 with the two studies inspected
  earlier.
- A reader noted that one preprint without an SAE cites a companion work that trains
  SAEs. No entry of the frame has a title that matches that work, so it is outside the
  frame as defined.

## A1. Enzyme function, 20 new splits

- 20 stratified splits with seeds 100 to 119, 3,886 fitting and 972 held-out proteins, 164
  classes, both poolings. None of the five splits of the first stage is among them and
  the two sets are not pooled. Intervals are 95% intervals of the corrected resampled t
  statistic (variance factor 1/20 + 972/3886, 19 degrees of freedom). Counts of splits
  are descriptive because the splits share proteins.
- All five predictions held.
  - a. Clipping raises the top-1 accuracy of the standardized magnitudes by 1.27 points
    (0.79 to 1.74), in 20 of 20 splits (0.72 to 2.26). Rule: mean at least 0.5 and
    positive in at least 16.
  - b. Macro AUROC: the binary input is above the standardized magnitudes in 20 of 20
    splits (mean 0.0175; 0.0099 to 0.0252) and below the clipped magnitudes in 18 of 20
    (mean 0.0049; 0.0014 to 0.0085). Rule: at least 16 each.
  - c. The concatenated input is 1.19 points (0.62 to 1.77) above the magnitudes when each
    is scaled as published, and 0.05 points (-0.29 to +0.38) above them when both scalers
    are fitted on the training proteins. Rule: at least 0.5, and within 0.3.
  - d. In top-1 accuracy the standardized, clipped, centred and unscaled magnitudes are
    each above the binary input in 20 of 20 splits (means 3.56, 4.83, 3.85 and 3.87
    points).
  - e. Residue pooling: clipping gives 1.45 points (0.82 to 2.08), in 20 of 20 splits;
    the binary input is above the standardized magnitudes in macro AUROC in 20 of 20; the
    clipped magnitudes are 0.0023 below the binary input (-0.0057 to +0.0012; above it in
    5 of 20). Rule: at least 1.0; at least 16; within 0.003.
- Reported without a prediction.
  - Residue pooling, top-1 accuracy against the binary input: standardized magnitudes
    -0.39 points (-1.43 to +0.66; above it in 7 of 20 splits), clipped +1.06 points (0.14
    to 1.99; 19 of 20), centred +0.57 points (-0.45 to +1.59; 17 of 20). Under the pooling
    that the text of the study describes, the order of the two inputs in top-1 accuracy
    therefore depends on clipping. The published values come from the script, which pools
    over all token positions, and prediction d concerns that pooling.
  - Top-5 accuracy: clipping gives 0.63 points (0.34 to 0.92) with padded pooling and 0.65
    points (0.24 to 1.06) with residue pooling. With residue pooling the standardized
    magnitudes are 0.65 points below the binary input (above it in 2 of 20 splits) and
    the clipped magnitudes 0.01 points below it (9 of 20). With padded pooling both are
    above it in 20 of 20.
  - Centring and no scaling, padded pooling: top-1 accuracy 0.28 and 0.31 points above
    the standardized magnitudes (-0.74 to +1.30 and -0.70 to +1.31; 10 of 20 each); macro
    AUROC 0.0039 and 0.0048 below the binary input (above it in 1 of 20 each). Centring
    with residue pooling: 0.96 points above the standardized magnitudes (0.14 to 1.78).
  - 1.2% to 1.4% of the latents (padded) and 1.3% to 1.5% (residues) are nonzero in fewer
    than 1% of the fitting proteins. The largest standardized held-out value is between
    2,157 and 21,779 (padded) and between 2,105 and 21,954 (residues). 17 of the 20 fits
    on unscaled magnitudes stopped at the limit of 500 iterations, as in the first stage;
    no other fit did.
- Consequence for the text, by the rule of the plan: the two observations that had been
  added after the first run (the order in macro AUROC and the lead of the concatenated
  input) are confirmed and stay in the text. No statement of the published text is shown
  to change under the pooling of the published values, so the scope sentence stays.
  With pooling over the residues, which the text of the study describes and which did
  not produce its published values, the standardized magnitudes are not above the binary
  input in top-1 accuracy (-0.39 points, -1.43 to +0.66) and are below it in top-5
  accuracy (-0.65 points, -1.13 to -0.18). The interval of the top-1 difference includes
  zero. The re-run is on a rebuilt data set. The ESI reports these values, and the main
  text gives the order under the pooling of the script and the two top-1 values with
  pooling over residues, as a comparison that had no prediction. In macro AUROC the
  binary input stays above the magnitudes under centring and with no scaling (19 of 20
  splits each), so the AUROC order under clipping differs from the order under
  centring; the main text and the ESI say so.

## A2. Neuropeptide classifiers at further numbers of latents

- Prediction a held, b, c and d failed (`audit7_predictions.csv`).
- b: under centring the layer-18 classifier is 0.56 and 0.72 points below its value at 320
  latents at N = 1,500 and 2,000 (limit 0.5). The standardized classifier is 3.64 and 4.79
  points below.
- c: the gain from centring is larger at 800 than at 450 and larger at 2,000 than at 800.
  It decreases twice between neighbours of the grid (200 to 320 and 450 to 650, by 0.024
  and 0.025 points); the rule allowed one decrease.
- Not in the plan: the median over folds of the gain, which rises at every step of the
  grid, and the observation that the mean at N = 450 contains one fold (fold 9) in which
  the standardized classifier is 10.99 points below the centred one. The published
  per-fold value of that fold agrees with the re-run (79.45 against 79.47 percent).
- d: the layer-60 classifier changes by 0.06 points or less up to N = 800 and by -0.11
  points at 1,500, and by -0.66 points at 2,000 (limit 0.3). Its decline from 540 to 1,000
  latents is 1.08 points standardized and 1.02 centred, which meets the second part of
  the rule.
- Sensitivity analysis of the plan (tolerance 1e-8, at most 50,000 iterations, layer 18):
  the gain from centring is 2.165 points at N = 800 and 4.372 at N = 2,000, against 2.109
  and 4.494 with the published solver settings.

## B1. Boltz-1 probing, rebuilt from public parts

- Coverage. 485 of the 486 proteins were processed (195,171 of 196,136 residues). The
  secondary-structure probes use the committed 393 proteins and 154,299 residues. The
  SwissProt probes use 98 of 99 proteins and 44,003 of 44,968 residues.
- Labels. Eleven of the 15 concepts have the committed number of positive residues. The
  four that differ are UniProt annotations as retrieved on the day of the run: helix
  3,130 (committed 2,810), strand 2,141 (2,033), turn 249 (275), low-complexity regions
  299 (278).
- Check of the extraction. The four pilot proteins were extracted again in the main run.
  At layers 20 and 47 their activations equal those of the pilots with one and with three
  recycling steps (largest absolute difference 0; `pilot_check.csv`).
- Check of the SAE codes. Reconstruction error 0.028 and 0.032 of the variance at layers
  20 and 47, against 0.029 and 0.030 in the published evaluation of the checkpoints; 256
  latents active per residue (`sae_check.csv`).
- Reproduction criteria, raw probe at layer 47 with the published scaling: both met.
  Largest absolute difference from the committed F1 over helix, strand and coil 0.002
  (criterion 0.02). Mean absolute difference over the 12 SwissProt concepts 0.022
  (criterion 0.05); the largest for one concept is 0.051.
- Predictions: all three held.
  a. The F1 of the SAE probe for each secondary-structure class, mean of three SAEs,
     changes by 0.0000 under clipping at both layers (rule: less than 0.005).
  b. The mean over the SwissProt concepts and SAEs changes by +0.0000 at layer 20 and
     +0.0001 at layer 47 (rule: less than 0.01).
  c. The mean lead of the raw probe over the SAE probe on the SwissProt concepts is
     0.010 with the published scaling and 0.010 with clipping at layer 20, and 0.017 and
     0.018 at layer 47 (rule: a change of less than 0.01).
- Reported without a prediction.
  - For single SAEs and concepts (90 values) the change of the SAE probe under clipping
    is -0.0008 to +0.0023; for the raw probe (30 values) it is -0.0018 to +0.0021.
  - Centring and no scaling, first SAE of each layer. Secondary structure: no F1 changes
    by more than 0.001. SwissProt concepts, mean change of F1: centring -0.0148 and
    -0.0169 for the SAE probe at the two layers and -0.0130 and -0.0135 for the raw
    probe; no scaling +0.0343 and +0.0142 for the SAE probe and +0.0370 and +0.0232 for
    the raw probe, with single concepts changing by up to 0.28. Fits at the limit of
    2,000 iterations: none with the published scaling; 17 and 37 of 60 centred SAE fits
    on the SwissProt concepts; 27 of 60 unscaled SAE fits at each layer; for secondary
    structure, 15 of 15 centred SAE fits at layer 47 and 11 and 15 of 15 unscaled SAE
    fits at the two layers. These differences therefore mix the scaling with incomplete
    optimization.
  - About 760 of the 2,048 latents are not constant in a fitting set. On average 4.4 of
    them at layer 20 and 14.4 at layer 47 are nonzero in fewer than 1% of the fitting
    residues. The smallest fitting sets hold 123,396 residues (secondary structure) and
    35,163 (SwissProt). The largest standardized held-out value is 134.8 at layer 20 and
    682.8 at layer 47 for the SAE code, against 7.4 and 17.8 for the raw representation.
- Control. With the labels exchanged between proteins of similar length, the F1 of the
  raw probe at layer 47 is 0.533, 0.206 and 0.626 for helix, strand and coil (0.845,
  0.822 and 0.904 with the true labels) and 0.345 or less for the SwissProt concepts.
  The control was run for the raw probe only.
- Departures from the plan and from the note.
  1. Memory. The plan named a reservation of 24 GiB. The card was shared with other
     jobs, and the note set a limit of 11.5 GiB for the first pass. Later passes ran with
     a limit of up to 12.6 GiB inside a reservation of 12.8 GiB, the largest that the
     queue admitted beside the other jobs. There were six passes. 444 proteins were processed
     at the first attempt and 41 after two to six attempts. The largest peak among the
     processed proteins is 11.9 GiB.
  2. One protein, A0A0B4KEE4 (965 residues, the longest of the list, in the SwissProt
     set), ran out of memory in every pass and is reported as not processed, as the note
     provides.
  3. Execution. From the later passes on, the proteins were processed shortest first,
     Python garbage collection and the release of cached GPU memory were called before
     each protein, and the allocator was run with `expandable_segments:True`. Several
     earlier failures had followed another failure in the same process. These changes
     concern memory use; the model, the inputs and the stored activations are those of
     the note, and the check on the pilot proteins above covers them.
  4. The extraction was started while the MSAs were still being retrieved, so the first
     two passes processed the proteins whose MSAs were present. One download from the
     server was not a readable archive; the request was repeated, and MSAs were obtained
     for all 486 proteins.
  5. Arms. The plan lists four arms for the SAE latents and the raw activations. The
     published and clipped arms were fitted for all three SAEs of each layer; the centred
     and unscaled arms were fitted for the first SAE of each layer only.
- The repository was read and not executed. The hooks, the SAE encoder, the label rules,
  the folds, the probe and the per-domain F1 were re-implemented
  (`audit7_boltz_extract.py`, `audit7_boltz_labels.py`, `audit7_boltz_probe.py`).
- Consequence for the text. The scope statement of the manuscript predicted no effect on
  a dense code with large fitting sets, and none was found. The main text reports this
  pipeline among the three in which the mean change under clipping was 0.001 or less.

## B2. interpreTFM, one layer

- Reproduction criterion met: the four published values of the layer are reproduced
  within 0.03 (largest deviation -0.015, SAE probe with standardization).
- Both predictions held.
- Differences from the published run that could not be removed: the gene means use every
  cell of the section (the published read-out averaged part of a store that is not
  distributed); the concepts come from the g:Profiler release current on the day of the
  run; the five splits were drawn with the seeds of the published stage (the published
  splits are not distributed).
- The repository was read and not executed. Its tokenization, forward pass, SAE encoder,
  concept selection, splits and probe were re-implemented (`audit7_itfm.py`).
- Values of the repository for six layers are in `audit7_numbers.txt`. They were read
  before the plan was written and are not results of this work.

## B3. SAFFRON, tutorial data

- Prediction held. The planning note had stated the opposite direction (a loss from the
  per-fold scaler); the dated plan replaced that sentence before any fit and gave the
  reason.
- Check: the in-sample fit with two latents selects the latents of the notebook and gives
  its R2 of 0.808.

## B4. Random-forest pipeline

- Not re-run. A random forest is unchanged by a positive affine rescaling of each
  feature apart from rounding, and its split thresholds lie inside the fitting range, so
  clipping a held-out value to that range changes no prediction.

## B5. Low-N fitness probes, every column clipped (note of 2026-12-12)

- Why. The re-run of October 2026 (`study18_lownsae.py`) has an arm `clip_rare`, which
  clips the columns that differ from their minimum in at most max(1, floor(0.01 n)) of
  the n training rows. That is one row at training sizes up to 96 and three rows at 384.
  The five re-runs of the audit stages clip every column. An independent reading of the
  manuscript text on 2026-12-12 found that the summary table and the summary figure
  showed `clip_rare` under the heading of the others. `audit_round7_lown_note.md` was
  written when the `clip_rare` result was known (lead 0.023 with and without it) and
  before any fit with every column clipped.
- Check. The arm with the published scaling equals the stored values of the October run
  in all 540 fits (largest absolute difference below 1e-15).
- Prediction (low confidence): the mean lead of the SAE probe changes by less than 0.01.
  Held: 0.0230 with the published scaling and 0.0193 with every column clipped (change
  -0.0037). The sign of the lead is the same in 29 of 30 cells; the SAE probe is ahead
  in 22 of 30 cells as published and in 23 of 30 with clipping.
- Not predicted. Clipping raises the mean test Spearman of both probes: the SAE probe by
  0.0143 (higher in 27 of 30 cells; 0.4355 to 0.4498) and the dense probe by 0.0180 (28
  of 30; 0.4126 to 0.4306). By training size the rise of the dense and of the SAE probe
  is 0.040 and 0.029 (6 variants), 0.033 and 0.021 (8), 0.013 and 0.014 (24), 0.003 and
  0.005 (96), 0.0004 and 0.002 (384). The share of standardized test values outside the
  training range is 33.0% (dense) and 24.9% (SAE) at 6 variants and 0.6% and 0.4% at
  384. The lead of the SAE probe falls from 0.022 to 0.012 at 6 variants and from 0.031
  to 0.018 at 8, and changes by 0.002 or less at the larger sizes.
- Where the rise is. Training sizes 6 and 8 carry 81% (dense) and 70% (SAE) of the rise
  summed over the five sizes. At those sizes the validation set is one variant, R2 is
  not defined for it, and every fit of both arms uses the smallest penalty of the grid,
  0.001. The published script (`linear_probe/run_probes.py`) does the same: it starts
  from the first penalty and replaces it only when a score exceeds the best so far.
- Denominators of the share outside the range. For the dense embedding the share with
  five scaler rows, 33.0%, is close to the 2/(n+1) = 33.3% expected for n exchangeable
  rows. For the SAE features the share is taken over all 4,096 columns (24.9%). On
  average 3,126 of them (1,708 to 3,995) vary in the five rows, and over those the share
  is at most 32.5%.
- Code of the repository. The run of October 2026 (`study18_lownsae.py`) imports the SAE
  class of the study's repository to compute the features; the run with every column
  clipped reads those stored features. This is the one re-run in which code of an
  audited repository was executed, and the ESI and the Methods say so.
- Departure from the note. Its rule for the text counts the pipeline among those that
  clipping does not change if the prediction holds. Under the rule the count would be
  two pipelines in which clipping raised the metric and four without a change. The
  prediction held, but the metric of both probes rises. The text therefore reports the
  pipeline apart from both groups, as one in which clipping raised both read-outs (the
  dense probe by more than the SAE probe) and the lead of the SAE probe fell from 0.023
  to 0.019.
- Over both stages the count of predictions is 23, of which 18 held and five failed.

## Detail of the first-stage re-runs that the ESI no longer gives

The ESI was shortened to one account per pipeline. The statements below were in its
earlier text; their numbers are in `audit6_np_numbers.txt` and `audit6_enz_numbers.txt`,
and `audit_round6_outcomes.md` gives the order of the stages.

Work that examines the scaling itself (read in the first stage, no code found).

- The appendix of a study of the ESMFold trunk (arXiv:2610.36226) compares two SAE codes
  by nearest-neighbour retrieval of protein families under three descriptors. As read
  from that appendix, the difference between the codes is +0.026 on one label and -0.008
  to -0.034 on three others with mean and maximum pooling, -0.024 to -0.084 when each
  latent is standardized before pooling, and +0.047 to +0.082 with a binary descriptor.
  Its authors conclude that the code has no protein-level advantage that survives the
  choice of descriptor. These values are quoted from that work and are not computed by
  any script of this repository.

Neuropeptide classifiers.

- The re-run was a departure from the protocol, which prescribes a re-run for exposed
  pipelines only.
- With 1,000 latents in both classifiers the Top-k code is ahead by 1.66 points under
  standardization (p = 0.07) and behind by 0.63 points under centring (p = 0.41). The
  Top-k classifier is the higher one in 6 of 10 folds under standardization and in 4 of
  10 under centring. The paired difference has a standard deviation of 1.8 to 2.1 points.
- With 320 latents the layer-18 accuracy is 1.96 points above the accuracy with 1,000
  latents under standardization (published values: 1.97) and 0.07 points above it under
  centring (higher in 4 of 10 folds).
- Post hoc common divisor: in single folds it differs from the published scaling by up
  to 0.34 points at N = 320 and 0.33 points at N = 1,000. Training accuracy at N = 1,000
  is 97.67 percent under centring and 97.99 percent under standardization.
- Solver tolerance: at the published tolerance the centred fits stop after 43 to 62
  iterations. With a tolerance of 1e-8 single folds change by up to 0.84 points; the
  difference between the two classifiers is 0.78 points under standardization and 0.25
  under centring; the common divisor gives 91.99 against 91.96 percent at N = 320.

Enzyme-subclass classifier, five splits.

- The published script casts the hidden states to single precision before the SAE, which
  it loads in bfloat16; the re-run keeps both in bfloat16. The fetch and selection steps
  were re-implemented and the published scripts were not run. The leave-one-class-out
  analysis of the study was not re-run.
- No pooled latent is nonzero in only one training protein.
- The two post hoc arms do not add up: together they give 0.97 of the 1.17 points, and
  0.21 points appear only when both sets are clipped. In four splits the arm that clips
  the latents at or above 1% gives 6 to 14 of the 9 to 17 proteins gained by full
  clipping; in the fifth it gives 2 of 6.
- Latents with a standardized held-out value above 62.3: 462 to 607 of those at or above
  1% (2.9 to 3.8% of them) and 17 to 24 of those below 1% (8.0 to 11.4%). Of the former,
  78 to 86% are nonzero in fewer than 5% of the training proteins and 96 to 98% in fewer
  than 10%, against 43% and 67% of all latents at or above 1%. The median ratio of such a
  value to the largest fitting value of its latent is 2.5 to 2.9. These values are 14 to
  19% of the held-out values that clipping changes, and no arm isolates them.
- The unscaled fits reached the limit of 500 iterations in four of the five splits.
- Order of the inputs in top-1 accuracy: the magnitudes lead the binary input by 3.50
  points with the published seed and scaling (published: 4.52) and by 5.04 points with
  clipping; over five splits by 3.40 points (1.95 to 4.01) and 4.57 points.
- Order in macro AUROC: binary 0.965 against standardized magnitudes 0.951 on average
  (smallest difference in a split 0.002); clipped magnitudes 0.973; with centring the
  binary input is above the magnitudes in four of five splits. One stored order is not
  reproduced: in the stored values the binary input is above the concatenated input
  (0.974 against 0.969), and in the re-run it is below it in all five splits.
- Residue pooling, published seed: the standardized magnitudes are 0.10 points above the
  binary input in top-1 accuracy (one protein) and 2.37 points above it with clipping.
  In top-5 accuracy they are below it (91.26 against 91.46 percent) and equal with
  clipping. Macro AUROC: binary 0.9797, standardized 0.9535, clipped 0.9796.
- Concatenated input: scaled as published it gives 85.08 percent with the published seed,
  and its standardized held-out values are at most 69.7. With the scaler fitted on the
  training proteins the top-1 accuracy is lower in all five splits (0.93 points on
  average; 0.62 to 1.13) and the macro AUROC falls from 0.973 to 0.952. Clipping then
  gives 84.53 percent on average, 0.21 points above the published arrangement (-0.21 to
  +0.93). The lead over the magnitudes is 0.97 points (0.62 to 1.34) when each is scaled
  as published, 0.04 points (-0.41 to +0.31) when both scalers are fitted on the training
  proteins, and 0.00 points (-0.41 to +0.51) when both are clipped. The concatenated
  input stays above the binary input in every split under each scaling (3.44 to 4.57
  points on average).
- The five splits share proteins, and no interval was given for their means. The 20 new
  splits of this stage are reported with a corrected interval (section A1).
