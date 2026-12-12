# Third stage: a pooled pipeline without selection of latents, and the solver tolerance

Written after an independent reading of the text of stages 1 and 2 and before either of
the runs below was started.

## What the reading found

1. The text said that pooled latents are rarely rare. The plan of the re-run had said
   that the latents are pooled and selected by their F1 score. The data of stage 2 show
   that pooling alone does not remove rare latents: of the 16,384 max-pooled latents of
   the ESMC-6B code, 7,015 to 7,369 are nonzero in fewer than 1% of the fitting sequences
   of a fold. The neuropeptide classifiers avoid them by selection.
2. One audited pipeline standardizes all pooled latents without selection. The
   enzyme-function study (YueHuLab/esmc-sae-enzyme-function, commit 3438608) averages the
   layer-60 code of the same ESMC-6B SAE over each protein, standardizes all 16,384
   columns on 3,894 training proteins and fits a logistic regression (C = 1, at most 500
   iterations) for 161 EC subclasses. Held-out values are not bounded. The protocol
   called a pipeline exposed only if its latents are not pooled, so this pipeline was not
   classed as exposed. That classification followed from the definition and not from a
   measurement.
3. In stages 1 and 2 the centred and unscaled fits stop after 43 to 93 iterations at the
   tolerance of the published code. The reader refitted three cases with a tight
   tolerance and found changes of single-fold test accuracy of up to 0.8 points.

## Run A: the enzyme-function pipeline

Data. The repository holds no list of its 4,868 proteins. The data set is rebuilt with
the logic of `fetch_microbial_enzymes.py` and `select_subset.py` (same query, fields,
caps per EC class, cleaning, length filter, sampling of at most 55 proteins per EC
subclass with seed 42) from the UniProt REST interface on the day of the run. UniProt
has changed since the study, so the proteins will differ. The numbers of proteins and
classes are reported beside the published 4,868 and 161.

Features. ESMC-6B and the layer-60 SAE as in stage 2. Two poolings: (i) as in
`extract_microbial_sae.py`, batches of eight in file order, mean over all token
positions of the padded batch; (ii) mean over the residues of each protein only.
Pooling (i) is the primary one. The binary variant is the 64 largest pooled values of
each protein.

Models. As in `benchmark_microbial.py`: classes with at least five proteins, one
stratified 80/20 split with seed 42, `LogisticRegression(max_iter=500, C=1.0)`. Arms:
binary without scaling (published), magnitudes with `StandardScaler` (published), the
same with held-out values clipped to the fitting range, centred, unscaled. Seeds 0 to 3
give four further splits for pooling (i). Whether a fit reached 500 iterations is
recorded. The leave-one-class-out analysis of the study is not re-run.

Comparison with the publication. Published top-1 accuracy: 0.7885 (binary) and 0.8337
(standardized magnitudes). If the re-run with the published scaling is within 0.02 of
both, it is described as a reproduction on a rebuilt data set; otherwise as a
reconstruction, with the differences given.

Predictions. (1) At least 30% of the 16,384 pooled latents are nonzero in fewer than 1%
of the training proteins. (2) Clipping changes the top-1 accuracy of the standardized
magnitudes on the seed-42 split by at least 0.5 points, upward. Confidence in (2) is
low: with 3,894 training proteins and 16,384 features the classifier may use rare
latents to recognise close homologues, in which case clipping could lower the accuracy
or leave it unchanged. The result is reported whatever its direction, including the
published order of the binary and the magnitude variant under each arm.

## Run B: solver tolerance in stages 1 and 2

The fits of stages 1 and 2 at 320 and 1,000 latents (layer 18) and 540 and 1,000 latents
(block 60) are repeated for the arms std, std_clip, center, none and the common divisor
with `tol = 1e-8` and at most 50,000 iterations, all ten folds. Reported: the quantities
of stages 1 and 2 beside the values at the published tolerance, and the iteration
counts. No prediction is made. The tables of the published tolerance stay the primary
ones because they reproduce the published pipeline; the text gives both.

Timestamp (UTC): 2026-12-11T19:04:34Z
