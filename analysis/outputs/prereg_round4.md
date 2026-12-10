# Analysis plan for the round-4 runs (written before the runs)

Written on 2026-12-10 (UTC) after a simulated second round of review and before any of the
runs below was started. This file is committed to the public repository before the runs, so
that the commit date is an external record of the order. It is a written analysis plan, not
a registration with a third party. Every result is reported whatever its direction.

Protocol for E9: folds, validation split, penalty grid, conventions and statistics of
`study13_main.py` and `round3_common.py` (position-held-out folds with the site-disjoint
validation block), unchanged. Median paired difference over 84 assays, 95% protein-cluster
bootstrap interval, sign test over 73 proteins. New tests form a third Holm family; the
Holm correction over all families together is also reported.

## E8. Top-64 cut of the released InterPLM L1 code (already run; no prediction)

`study15_interplm.py` ran, in the first revision, a Top-64 cut of the released L1 code
(`sae_topk`) at ESM-2 layers 18, 24 and 30 under the twelve conventions with random folds.
The results are in `outputs/study15/` and `outputs/study15_16_numbers.txt` and were not
reported in the manuscript. They were seen before this plan was written (under z-scoring
the cut code reaches a median R2 of 0.41 and 0.40 at layers 18 and 24, against 0.002 and
0.057 for the full code), so no prediction is made. They will be reported as a test of
whether the difference between the L1 release and the Top-k releases comes from the
retention of weakly active rare latents: same model, same dictionary, same assays, with and
without the cut. Numbers to be tabulated from the stored outputs: median R2 of the full and
the cut code under z-scoring, clipping, centring and the selected convention; the gap of
each to the dense input; the change of the cut code under clipping.

## E9. Clipping with positions held out, for the released Top-k codes

Gap: the clipping test that isolates the rare-latent mechanism was run for the seven
released Top-k codes under random folds only (change of 0.003 or less). With positions held
out the gap of the deeper Top-k codes to the dense input is larger under z-scoring than
under centring (0.06 to 0.10 against 0.013 or less), and no clipping arm exists there.

Run (`study25_position_clipping.py`): position-held-out folds with the site-disjoint
validation block; ESMC-6B blocks 20, 40, 60, 70 and InterProt layers 16, 24, 32; released
Top-k code and pre-Top-k code; conventions z, z with validation and test values clipped to
the fitting range (`zclip`), and the same clipping for rare latents only (`zclip_rare`).
Reproduction check before the full run: the z arm equals the stored values of study22 and
study24 on three pilot assays (within 1e-5 for the Top-k code). Negative control: outcome
permuted, held-out R2 at or below zero.

Prediction: with positions held out, clipping changes the released Top-k code by more than
under random folds. At ESMC-6B blocks 60 and 70 and at InterProt layer 32 the change is at
least 0.01; at blocks 20 and 40 and at layers 16 and 24 it is below 0.01. Clipping rare
latents alone gives most of the change. For the pre-Top-k codes clipping recovers most of
the z-scored loss, as under random folds.

Decision rule: if clipping changes a released Top-k code by more than the equivalence
margin of 0.0198 at any of the seven SAEs, the manuscript states that the rare-latent
mechanism acts on released Top-k codes at unseen positions, names the SAEs, and limits the
statement "the released Top-k codes show little of this effect" to random folds in the
abstract and the Conclusions. If the change is 0.0198 or less at all seven, the manuscript
states the largest value found.

## E10. Per-residue classification probes on ESM-2 650M (secondary structure)

Gap: every result of the paper is a regression probe on a few hundred to a few thousand
variants of one protein. Published protein-SAE work also fits per-residue classification
probes on many proteins. Whether per-feature standardization distorts such a probe is not
known.

Data: the NetSurfP-2.0 training set and the CB513 test set as distributed in the Hugging
Face dataset `proteinea/secondary_structure_prediction` (three-state labels). Sequences
longer than 1,022 residues are dropped. Residues without a label are dropped.

Design:
- Model and layer: ESM-2 650M, layer 24, float32. Layer 24 is the layer for which both the
  InterPLM L1 SAE and the InterProt Top-k SAE are released.
- Representations: dense activation (1,280), released InterPLM L1 code (10,240), released
  InterProt Top-k code (4,096), InterProt pre-Top-k code (4,096).
- Training sets: 10, 30, 100, 300 and 1,000 proteins drawn at random from the training set,
  three draws each (seeds 0, 1, 2), nested within a draw (the 30 contain the 10, and so on).
  Validation: 100 further proteins of the same draw. Test: CB513, all residues.
- Probe: multinomial logistic regression with an L2 penalty, fitted to convergence
  (L-BFGS), checked against scikit-learn on a small problem before the full run. Two
  settings: the penalty selected on validation log-loss from C in {1e-4, 1e-3, ..., 1e2},
  and the scikit-learn default C = 1 with no selection.
- Conventions: none (raw activations), per-feature z-scoring, max-abs scaling, centring,
  and z-scoring with validation and test values clipped to the fitting range.
- Endpoints: three-state accuracy on CB513 (primary) and mean log-loss on CB513.
- Statistics: for each training size, the difference between conventions within a
  representation and between representations within a convention, averaged over the three
  draws, with a 95% bootstrap interval over the test proteins.

Prediction: the effect is smaller here than in the regression probes, because the fitting
set is large and accuracy is not sensitive to a few extreme predictions.
(a) At 300 and 1,000 training proteins, z-scoring changes the accuracy of every
representation by less than 0.01 relative to centring.
(b) At 10 and 30 training proteins, z-scoring lowers the accuracy of the L1 code relative
to centring by more than it lowers that of the dense input, and clipping removes at least
half of that difference.
(c) Log-loss is affected more than accuracy: at 10 and 30 proteins the L1 code under
z-scoring has a higher log-loss than under centring.
(d) The released Top-k code changes by less than the L1 code at every size.

Decision rule: if at any training size the L1 code under z-scoring trails its centred
version by more than 0.02 in accuracy, the manuscript states that the effect reaches
per-residue classification at that size and gives the size. If not, the manuscript states
that the effect was not found in per-residue classification, gives the largest difference,
and limits its recommendation to regression probes on small variant sets. The result is
reported in the main text either way.

## Changes to the text

A section on changes to the manuscript text, which did not depend on these runs, is omitted
from this copy.

Timestamp (UTC): 2026-12-10T03:02:51Z
