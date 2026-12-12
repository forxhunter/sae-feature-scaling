# Outcomes of the wider audit and of the re-run that followed it

Written on 2026-12-11 after the runs. Seven files were written before the steps they
describe and are unchanged: the protocol (`audit_round6_protocol.md`), the plan of the
re-run (`audit_round6_rerun_plan.md`), the note on its second stage
(`audit_round6_rerun_stage2.md`), the post hoc note (`audit_round6_posthoc_note.md`), the
note on the third stage (`audit_round6_stage3.md`) and its two post hoc notes
(`audit_round6_stage3_posthoc_note.md`, `audit_round6_stage3_posthoc_note2.md`). Numbers
are in `audit_round6_numbers.txt`, `audit6_np_numbers.txt` and `audit6_enz_numbers.txt`.

## Audit

- Frame: 330 works citing one of the three SAE releases (`audit_round6_frame.csv`).
- 39 distinct works train or use an SAE on a protein or nucleic-acid model. 18 describe a
  supervised read-out on SAE latents, 16 do not, and 5 could not be decided.
- The read-out code of 12 of the 18 was read. Four standardize each latent, two apply
  another per-feature scaling, six apply none. With the two protein studies audited
  earlier, 5 of 14 standardize.
- One pipeline is exposed in the sense of the protocol: the Boltz-1 probing study
  standardizes per-residue SAE latents in each fold and does not bound held-out values.
  Its activations are not public and the repository has no code to extract them, so it
  was not re-run. The authors were not contacted.
- Of nine works on single-cell, spatial and chemical models, six describe a read-out,
  three have public code, and two of the three standardize each latent.

## Departures from the protocol

1. The frame was screened by keyword on title and abstract before reading. Works without
   an SAE term were read only if their topic made the use of an SAE possible (28 works,
   chosen by title; three of them are distinct works that use one, and two are other
   versions of a work found by the screen). The protocol did not describe this screen. A
   work that uses an SAE without saying so in its title or abstract, outside those 28,
   was missed.
2. Works on single-cell, spatial-transcriptomic and chemical models were kept as a second
   group. The protocol names models of biological sequences or structures; the second
   group is reported separately and is not in the counts of the first.
3. One pipeline that standardizes pooled latents was re-run although the protocol
   prescribes a re-run for exposed pipelines only. The reason is in the plan of the
   re-run.
4. Three pipelines whose read-out is of a type that the protocol does not list (nearest
   neighbours, one gate per latent, a convolutional network) were counted among the 12
   with code read. None of them scales the latents. Without them four of nine
   standardize, and five of 11 with the two studies audited earlier.
5. Sixteen works of the frame have no abstract in the index and were not read.
6. The first reading of each work was done by five automated readers that followed one
   written brief (`audit_round6_brief.md`). Every classification as standardizing
   was then checked by a second reading of the code at the commit given, and after the
   re-runs the nine other pipelines with code read were read a second time at the
   location given; no classification changed. One note of
   the first reading was wrong and was corrected at that step: the appendix of the ESMFold
   trunk study reports a change of sign of a difference between two codes under
   different descriptors, not a loss on every task from standardization.

## Re-run of the neuropeptide classifiers

- Provenance. The note on the second stage (17:40:56Z) was written after the first run
  of stage 1. The stage-1 result file `audit6_np/probe_results.csv` was written again at
  17:48Z, after the option for layer 60 had been added to the script; the file of the
  first run is kept as `audit6_np/probe_results_first_run.csv`, and its 160 test
  accuracies are identical.
- Not in the plan: the paired t tests under each scaling, the comparison with 1,000
  latents in both classifiers, and the difference between 320 and 1,000 latents of the
  layer-18 classifier (1.96 points under the published scaling, 0.07 under centring).
- Reproduction. Layer 18: mean absolute difference to the published test accuracy per
  fold 0.03 points at 320 latents (largest 0.11). Layer 60: 0.08 points at 540 latents
  (largest 0.36). Both are within the 0.5 points set in advance.
- Prediction of the plan (clipping changes the mean test accuracy at 320 latents by less
  than 0.1 points): held. The change is +0.003 points. No selected latent is rare; the
  least frequent is nonzero in 19,987 fitting sequences.
- Condition for stage 2 (centring or clipping changes it by more than 0.2 points): met by
  centring, +0.43 points (higher in 8 of 10 folds). Stage 2 was run.
- Layer 60: centring changes the mean test accuracy at 540 latents by -0.05 points.
- The published difference between the two classifiers, +0.78 points (layer 60 higher in
  6 of 10 folds), is +0.31 points under centring (4 of 10 folds). The difference is
  smaller under centring in 9 of 10 folds. With 1,000 latents in both classifiers the
  difference is +1.66 points under the published scaling and -0.63 under centring.
- The paired difference has a standard deviation of about 2 points over the ten folds
  under every scaling, so neither +0.78 nor +0.31 is distinguishable from zero. The
  repository of the study reports p = 0.21 for the difference (`data/reported_values.csv`);
  its preprint describes the layer-18 classifier only.

## Post hoc diagnostic (`audit_round6_posthoc_note.md`, `audit6_np_posthoc.py`)

- Not planned. Written down before it was run.
- Dividing all selected latents by one number (their median fitting standard deviation)
  after centring gives the test accuracy of the published scaling: 92.01 against 91.97
  at 320 latents of layer 18, and 90.08 against 90.01 at 1,000. Centring alone gives 92.40
  and 92.32. The difference between standardization and centring on the layer-18 code is
  therefore accounted for by the strength of the fixed L2 penalty and not by a reweighting
  of latents against each other.
- The median fitting standard deviation of the selected latents is 0.066 on the layer-18
  code and 1.83 on the layer-60 code. Standardization multiplies the first by about 15
  and divides the second by about 1.8, so the same `StandardScaler` step followed by the same
  fixed penalty changes the effective penalty of the two codes by different amounts.
- The penalty was not tuned in this re-run, because the published code does not tune it.

## Independent reading and third stage (`audit_round6_stage3.md`)

An independent reading of the text of stages 1 and 2 against the result files and the
audited code found, among smaller points, three things that changed the work.

- The text said that pooled latents are rarely rare. The plan had said pooled and selected
  by F1. Of the 16,384 max-pooled latents of the block-60 code, 7,015 to 7,369 are nonzero
  in fewer than 1% of the fitting sequences of a fold. The text was corrected.
- One audited pipeline (enzyme function) standardizes all pooled latents without
  selection. The protocol's definition of an exposed pipeline excluded it because it
  pools. It was re-run (run A).
- The centred fits of stage 1 stop early at the published tolerance. The fits at 320
  and 1,000 latents (layer 18) and at 540 and 1,000 latents (layer 60) were repeated with
  a tight tolerance (run B).

Run A, enzyme-function classifier.

- Data set rebuilt from UniProt release 2026_04 with the logic of the published scripts:
  4,858 proteins in 164 classes with at least five members (published: 4,868 and 161).
- Comparison with the publication: top-1 accuracy 80.45% (binary) and 83.95%
  (standardized magnitudes) against 78.85% and 83.37%. Both within the 0.02 set in
  advance.
- Prediction 1 (at least 30% of the pooled latents nonzero in fewer than 1% of the
  training proteins): failed. The share is 1.3% (211 to 217 latents).
- Prediction 2 (clipping raises top-1 accuracy on the seed-42 split by at least 0.5
  points; low confidence): held. The change is +1.54 points, and +1.17 on average over
  five splits (0.62 to 1.75, higher in all five). Macro AUROC rises from 0.949 to 0.975
  on the seed-42 split and from 0.951 to 0.973 on average over five splits.
- Post hoc arms (`audit_round6_stage3_posthoc_note.md`), means over five splits:
  clipping only the latents below 1% gives +0.12 points; clipping only the others gives
  +0.84 points. The two add up to 0.97 of 1.17 points. In one split (seed 1) the second
  arm gives 2 of the 6 proteins gained by full clipping.
- Order of the binary and the magnitude input. Top-1 and top-5 accuracy: magnitudes
  above binary in every split and under every scaling. Macro AUROC, which the published
  code stores and the text of the study does not report: binary above the standardized
  magnitudes in the stored values (0.974 against 0.944) and in five of five splits;
  clipped magnitudes above binary in five of five splits.
- One stored order is not reproduced: in the stored values the binary input has a higher
  AUROC than the concatenated input (0.974 against 0.969); in the re-run it is lower in
  five of five splits.
- Residue pooling (one run, seed 42), which is what the text of the study describes and
  not what its script does: clipping raises top-1 accuracy by 2.26 points; in AUROC
  binary 0.9797, standardized magnitudes 0.9535, clipped magnitudes 0.9796 (no
  reversal); in top-5 accuracy the standardized magnitudes are below binary (91.26
  against 91.46).
- The comparisons in AUROC and top-5 accuracy were added after the run; the note of the
  third stage names no metric for the order of the inputs.
- Not done: the leave-one-class-out analysis of the study; the magnitudes alone with a
  scaler fitted on all proteins.

Second post hoc note for run A (`audit_round6_stage3_posthoc_note2.md`): the concatenated
input and the latents with extreme held-out values.

- Prediction (a), concatenated input scaled as published within 0.02 of the published
  0.8563 on the seed-42 split: held (0.8508).
- Prediction (b), scaler fitted on the training proteins gives a lower top-1 accuracy on
  the seed-42 split (low confidence): held (0.8405; lower in five of five splits, mean
  -0.93 points).
- Prediction (c), the clipped arm within 0.5 points of the published arrangement on the
  seed-42 split: failed (+0.93 points; mean over five splits +0.21).
- Prediction (d), lead of the concatenated input as published over the clipped
  magnitudes below 1 point on the mean of five splits (low confidence): held (-0.21).
- Lead of the concatenated input over the magnitudes alone: published 2.26 points; in
  the re-run 0.97 when each is scaled as published, 0.04 (-0.41 to +0.31) when both
  scalers are fitted on the training proteins, 0.00 when both are clipped.
- Latents at or above 1% with a standardized held-out value above 62.3: 462 to 607 per
  split, nonzero in a median of 2.7 to 2.9% of the training proteins; 78 to 86% of them
  below 5%.

Run B, solver tolerance 1e-8 in stages 1 and 2.

- Layer 18: centring minus standardization +0.49 points at 320 latents (higher in 10 of
  10 folds) and +2.39 at 1,000. Block 60: -0.05 at 540. Difference between the two
  classifiers: 0.78 points under standardization, 0.25 under centring.
- Single folds of the centred fits change by up to 0.84 points between the two
  tolerances. The tables keep the published tolerance.

A second independent reading, of the text written for the third stage, found among
smaller points that the order of the two inputs of the enzyme study had been checked in
top-1 accuracy only, that the study has a third input that run A had not covered, that
reading only part of the frame had not been called a departure in the text, and that the
1% split of the post hoc arms was described more strongly than the arms support. The
second post hoc note above and the second reading of the nine pipelines followed from it.

Further corrections from the first reading: the comparison with 1,000 latents in both
classifiers was not in the plan and is now labelled so; "smaller in 9 of 10 folds" was
ambiguous and now reads that the signed difference decreases in 9 of 10 folds; the
Boltz-1 probes report F1 and not accuracy, and their code is a Top-k code with one eighth
of the latents active.
