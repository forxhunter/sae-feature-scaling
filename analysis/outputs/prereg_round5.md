# Analysis plan for the round-5 analyses (written before the runs)

Written on 2026-12-10 (UTC), before any run
or pilot of studies 27 and 28 below. It is a written analysis plan kept with the analysis
code. It was not registered with a third party, so its date rests on our own record. Every
result is reported whatever its direction.

What had been seen when this plan was written:

- All results of rounds 1 to 4.
- For A1: the ordering of the ten released codes had already been computed once from the
  stored per-assay tables. A1 therefore carries no prediction.
- For B1: on three pilot assays (ERBB2_HUMAN_Elazar_2016, R1AB_SARS2_Flynn_2022,
  TAT_HV1BR_Fernandes_2016) the number of latents in each magnitude bin defined below was
  counted from the activations of fold 0, to check that no bin is empty. No outcome and no
  probe result was read. About 15% of the rare latents fell in the two lowest bins, about
  65% in the third and about 20% in the highest. The bin edges were fixed before this
  count and were not changed after it.

Protocol for B1 and B3: folds (`random_folds`, seed 11), inner validation split
(`inner_split`), penalty grid (`GRID`), conventions and fits (`fold_fit`, `run`) of
`study13_main.py`, unchanged. `fold_fit` gains a registry of column masks for clipping;
with an empty registry it is the function used before, and stored arms are reproduced on
three pilot assays before each full run (centring within 1e-5 in R2; arms under z-scoring
of the sparse codes are reported with their difference, because they are known to move
with the thread count). Negative control: every arm repeated with the outcome permuted on
the pilot assays; held-out R2 at most 0.02.

Statistics: median over the 84 assays of the paired difference, 95% protein-cluster
bootstrap interval, number of proteins in which the difference is positive
(`summarize_study13.contrast`). Round 5 adds no hypothesis test. The three Holm families of
the manuscript are not changed.

## A1. Ordering of the ten released codes under each scaling (no new fit; no prediction)

Input: the stored per-assay R2 of the ten released codes under random folds, fold
permutation 11 (`study13_wide_r2.csv`, `study15_wide_r2.csv`, `round3_study22_wide_r2.csv`,
`round3_study24_wide_r2.csv`), under z-scoring, centring and the convention selected on
validation.

Reported (`analyze_code_ordering.py`):
- median R2 and rank of each code under each convention;
- Kendall tau between the ordering of the ten medians under z-scoring and under the
  selected convention, and the number of the 45 pairs whose order differs, by medians and
  by the majority of assays;
- the number of assays in which the code with the highest R2 differs between the two
  conventions, and in which it is an L1 code under each;
- the loss, in R2 under the selected convention, from choosing the code of an assay by its
  z-scored R2;
- 95% intervals from resampling whole proteins;
- the same comparison between z-scoring and centring;
- for the four codes that have fold permutations 12 and 13 (the three L1 codes and the
  Top-k code of block 60), the ordering under each permutation.

Reported as description. The text states that the ten medians under the selected
convention lie within about 0.05 of one another, so reversals between neighbouring codes
carry little weight.

## B1. Magnitude of the rare latents of the released L1 codes

Gap: the title names "weakly active rare latents". "Weakly active" has no quantitative
definition, and the only control on magnitude is for the pre-Top-k code of block 60.

Run (`study27_magnitude.py`): released InterPLM L1 codes at ESM-2 650M layers 18, 24 and
30, the 84 assays, random folds.

Definitions, computed on the fitting rows of each fold:
- rare: nonzero on fewer than 1% of the fitting rows (the rule of `fold_fit`);
- magnitude ratio of a latent: its largest activation in the fitting rows divided by the
  median of all nonzero activations of the code in the fitting rows;
- magnitude bins: below 0.01, 0.01 to 0.1, 0.1 to 1, and 1 or more.

Arms, all with per-feature z-scoring fitted on the fitting rows:
1. `z`, `center`, `zclip`, `zclip_rare`, `zclip_common` (already stored; reproduction and
   reference).
2. Clipping one cell: validation and test values clipped to the fitting range for the
   latents of one cell only, for the eight cells (rare or common) x (four bins).
3. Cumulative clipping: rare latents with ratio below 0.1; rare latents with ratio below 1.
   Rare latents with ratio of 1 or more are the fourth rare cell of arm 2.
4. Threshold: every activation below tau times the median nonzero activation of the assay
   is set to zero before the folds are drawn, tau in {0.001, 0.01, 0.1}; conventions `z`
   and `center`.

Recovery of an arm is the median paired difference of its R2 from the `z` arm.

Per fold and cell the script also records the number of latents, the number of held-out
entries above the fitting maximum, and the median factor by which they exceed it.

Predictions:
- P1. At each layer, clipping the rare latents with ratio below 0.1 recovers at least half
  of what clipping all rare latents recovers.
- P2. At each layer, clipping the rare latents with ratio of 1 or more recovers less than
  a quarter of what clipping all rare latents recovers.
- P3. Clipping the common latents of any bin changes R2 by less than 0.01.
- P4. The threshold arm under z-scoring recovers less than clipping all rare latents at
  every tau.

Decision rule, applied to the three layers together:
- If P1 holds at all three layers, the manuscript defines a weakly active latent as one
  whose largest activation in the fitting rows is below one tenth of the median nonzero
  activation of the code.
- Otherwise, if clipping rare latents with ratio below 1 recovers at least half of the
  rare-latent recovery at all three layers and rare latents with ratio of 1 or more recover
  less than half at all three, the definition uses the median nonzero activation as the
  boundary.
- Otherwise the words "weakly active" are removed from the title and the text refers to
  rare latents; the result is reported as it is.

## B3. Fitting-size curve for the regression probes

Gap: the dependence of the effect on training size is measured for the classification
probe only. The 84 assays are capped at 1,500 variants, so sizes above the present ones
cannot be reached with the stored activations; the curve goes downward only.

Run (`study28_size_curve.py`): the 84 assays, random folds. Two families: ESM-2 650M layer
24 (dense input, released InterPLM L1 code) and ESMC-6B block 60 (dense input, pre-Top-k
code, released Top-k code).

Design: the five test folds are unchanged. Within each outer fold, the rows outside the
test fold are subsampled without replacement to 48, 96, 192 and 384 rows, three draws per
size, the same rows for every representation of a family. The subsample is then split
into fitting and validation rows by `inner_split` (85% and 15%). An assay enters a size
only if it has that many rows outside a test fold. The full size is the stored design and
is run again as the reproduction check. Conventions: the six of the selection pool (so
that the selected convention is available) and `zclip`.

For each size the R2 of an assay is the mean over the three draws. The gap of a code is
the R2 of the dense input minus the R2 of the code under the same convention.

The 1% rule for rare latents has no meaning with 40 fitting rows. Per size the script
records instead the number of live latents, the number nonzero on exactly one fitting
row, the number nonzero in test rows and in no fitting row, and the largest standardized
test value.

Predictions:
- P5. For the L1 code, the median gap under z-scoring at 96 rows is larger than at the
  full size.
- P6. For the L1 code, the median gap under the selected convention is within 0.02 of its
  full-size value at every size.
- P7. For the released Top-k code, clipping changes the median R2 by less than 0.005 at
  every size.
No prediction is made for the pre-Top-k code.

Decision rule: the abstract and the Conclusions state the range of fitting sizes over
which the z-scored gap of the L1 code exceeds the equivalence margin of 0.0198, and give
the gap at 96 rows and at the full size. If the gap is below the margin at any size, the
text names those sizes and limits the recommendation accordingly.

Timestamp (UTC): 2026-12-10T22:40:07Z

Note on this copy: a clause in the first sentence about the occasion for writing the plan is omitted.
Nothing else differs from the file as timestamped.
