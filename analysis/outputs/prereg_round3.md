# Predictions and decision rules for the round-3 runs

Written on 2026-12-08 before any full run of experiments E1 to E7 was started. Pilot runs
on three assays (reproduction checks and permuted-outcome controls) may precede the full
runs; they are not used to change what is written here. Every result is reported whatever
its direction.

Protocol for all experiments: folds, inner validation split, penalty grid and convention
pool of `study13_main.py`; median paired difference over assays; 95% protein-cluster
bootstrap interval; sign test over proteins; equivalence by the 90% interval against the
margin of ESI Section S4. New tests form a second Holm family and leave the 13 tests of
Table S6 unchanged.

## E1. Released L1 codes (InterPLM, ESM-2 layers 18, 24, 30): position-held-out folds; permutations 12 and 13
Prediction: with positions held out every representation predicts weakly (dense median R2
near 0.03, as at block 60). Under z-scoring the released code is far below the dense
input, and centring removes the difference. Under permutations 12 and 13 the median gap
is within 0.01 of the seed-11 values (0.39-0.53 under z-scoring, 0.02-0.04 selected).
Decision rule: the text states the L1 gap for random folds and adds the position-fold
numbers as found. If the z-scored gap is absent with positions held out, the text says so.

## E2. Blocks 20, 40, 70 of ESMC-6B: twelve conventions, clipping, position folds, random projection
Prediction: clipping changes the R2 of the released Top-k code by less than 0.005 at each
block. Clipping only the rare latents recovers most of the z-scored loss of the pre-Top-k
code at each block.
Decision rule: "at each of the four blocks" is written only where the result holds at
each block; otherwise the blocks where it fails are named.

## E3. float32 repeat for blocks 20, 40, 70
Prediction: at each block at least 90% of the latents that are rare in float16 have
identical support in float32 (median over assays); the direction of the z-scored
comparisons is unchanged in at least 80 of 84 assays; medians under the selected
convention agree within 0.005.
Decision rule: if a block fails any of the three, the precision section reports the
failure and the main text no longer says that the rare latents are not a float16 product
for that block.

## E4. k selected inside the folds (block 60)
Prediction: under the bounded conventions the R2 curve rises with k up to the full code.
k selected on validation is large (at least 1,024 in most folds); the nested-k code
matches the full pre-Top-k code within the equivalence margin and does not exceed the
dense input.
Decision rule: if the nested-k code exceeds the dense input or the full code by more than
the margin, the Results state that an intermediate sparsity is better than both, and the
statement that the cost of the released code is incurred at the cut is revised.

## E5. Lasso and MLP for the L1 codes; tuned MLP
Prediction: under z-scoring the L1 code is far below the dense input with lasso and with
the MLP, and a bounded convention removes most of that difference. No prediction is made
about whether a tuned MLP closes the 0.09-0.14 gap of the SAE codes to the dense input at
block 60.
Decision rule: the sentence on the untuned MLP is replaced by the tuned result. If tuning
closes the gap, the statement that equivalence holds for linear read-outs only is revised.

## E6. Ranking analysis of ESI Section S9
Prediction: few or no rare latents among the members of the shared-positive and
antagonistic groups. The primary comparison stays null under centring and under the 25%
floor in all four libraries.
Decision rule: if the primary comparison is positive and significant after Holm
correction under a bounded convention in any library, the ESI reports it as a result that
depends on scaling and the null statement is restricted to z-scoring.

## E7. InterProt Top-k SAEs on ESM-2 650M
Prediction: the pre-Top-k code is distorted under z-scoring. For the released Top-k code,
clipping changes R2 by less than 0.005 and the gap to the dense input moves by a few
hundredths between z-scoring and the selected scaling.
Decision rule, fixed before the run: if clipping changes the R2 of the released Top-k
code by more than 0.05, or its gap changes by more than 0.1, the title and abstract are
changed to say that the effect on Top-k codes differs between releases.
If the forward pass of the release cannot be established from its public code, E7 is
dropped and the response says that it was attempted.
Timestamp (UTC): 2026-12-08T21:39:41Z

## Amendment 1, written before any full run
While writing the scripts it was found that the stores are ordered by position in 56 of
the 84 assays and nearly so in the other 28 (about 1.6% of adjacent rows out of order).
The position-held-out folds of the existing block-60 analysis take the last 15% of each
training split in store order as validation set, so a median of 3% (at most 27%) of
validation variants lie at a site that also occurs in the fitting set. Test sites are
disjoint from both in every case.
Change: all new position-held-out analyses (E1, E2, E7) use a validation block cut at a
site boundary after ordering by position (`round3_common.strict_position_inner`), and the
block-60 position-held-out arms are re-run under the same split so that every SAE shares
one design. The existing block-60 numbers are kept in the outputs and the difference is
reported. Prediction: the block-60 medians change by less than 0.01 in R2.
Amendment 1 timestamp (UTC): 2026-12-08T21:41:42Z

## Amendment 2, written before the E6 runs
The ridge penalty grid of the ranking analysis (1e-2 to 1e5) was fixed for z-scored
columns. Under centring the columns are on a smaller scale. The three conventions are run
with that grid, and the share of selected penalties at either end of the grid is reported
for each. If more than 5% of the selections of a convention lie at an end, that convention
is also run with the grid of the 84-assay analysis (1e-4 to 1e9), and both are reported.
Amendment 2 timestamp (UTC): 2026-12-08T21:44:40Z

## Amendment 3, written before any InterProt probe was fitted
Forward pass of the InterProt SAE, from `interprot/sae_model.py` of the public repository
(`SparseAutoencoder.get_acts`): per-token standardization with eps 1e-5, subtraction of
`b_pre`, encoder `w_enc`, `b_enc`, the k largest pre-activations kept and rectified. The
checkpoints do not store k; the usage code of the release builds the model with its
default k = 128, and that value is used. Dictionary size 4,096. Layers: 24 (the checkpoint
the release recommends, activations already stored), and 16 and 32, chosen now to span the
depth of the model, from a new float32 pass. Acceptance test before any probe: at most 128
nonzero latents per token and a reconstruction that explains more than half of the
variance of the activations around the token mean at k = 128. If it fails, E7 is dropped.
Amendment 3 timestamp (UTC): 2026-12-08T21:46:45Z

## Amendment 4, written after the first tuned-MLP run (E5) and before the wider grid was run
In the tuned MLP (widths 64, 256, 1024; weight decay 1e-4, 1e-2, 1) the largest weight decay
was selected in 62% to 88% of folds, depending on the representation, and the smallest width
in 32% to 56%. The grid therefore did not bracket the selected configuration. A second run
uses widths 16, 64, 256, 1024 and weight decay 1e-4, 1e-2, 1, 10, 100, with everything else
unchanged (block 60, and the L1 code at ESM-2 layer 24). Both runs are reported. The
manuscript quotes the wider grid as the tuned MLP and gives the share of selections at each
end of it. No prediction is made about the size of the gap to the dense input.
Amendment 4 timestamp (UTC): 2026-12-09T05:38:19Z
