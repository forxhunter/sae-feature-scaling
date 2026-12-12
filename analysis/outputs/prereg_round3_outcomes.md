# Outcomes of the experiments preregistered in prereg_round3.md

Written after the runs. `prereg_round3.md` holds the predictions and decision rules and was
not edited after the runs started, except for the dated amendments it contains. Numbers are
medians over 84 assays of held-out R2 or of paired differences in it, with 95%
protein-bootstrap intervals in brackets; they are printed by `summarize_round3.py`
(`round3_numbers.txt`), `summarize_study19.py` (`study19_numbers.txt`) and
`summarize_study20.py` (`study20_numbers.txt`).

## E1. InterPLM L1 codes: positions held out, fold permutations

| Prediction | Outcome | Held? |
|---|---|---|
| Every representation predicts weakly with positions held out (dense median R2 near 0.03) | Dense input under the selected convention: -0.019, -0.006, +0.125 at layers 18, 24, 30; site plus amino-acid baseline -0.025 | Yes at layers 18 and 24. At layer 30 the dense input reaches 0.125. |
| Under z-scoring the released code is far below the dense input | Dense minus code: +0.098 [0.055, 0.127], +0.112 [0.062, 0.247], +0.276 [0.203, 0.403] | Yes |
| Centring removes the difference | -0.010, +0.019, +0.020; the interval excludes zero at layer 30 (0.006 to 0.044) | Yes at layers 18 and 24; a gap of 0.020 remains at layer 30 |
| Permutations 12 and 13 within 0.01 of seed 11 | z-scoring: ranges 0.081, 0.010, 0.026 over the three seeds; selected: 0.001, 0.008, 0.005 | No for z-scoring at layers 18 and 30. Yes for the selected convention. |

Consequence: the text gives the z-scored gap as a range over permutations and says that its
size varies with the split.

## E2. ESMC-6B blocks 20, 40, 70

| Prediction | Outcome | Held? |
|---|---|---|
| Clipping changes the released Top-k code by less than 0.005 at each block | +0.003, +0.003, +0.001 | Yes |
| Clipping only the rare latents recovers most of the z-scored loss of the pre-Top-k code | +0.346, +0.190, +0.279, against +0.331, +0.188, +0.338 for the selected convention | Yes |

Also found: under the selected convention the pre-Top-k code is inside the equivalence margin
at each block. With positions held out the apparent encoding loss under z-scoring is 0.039,
0.047, 0.201, 0.182 at blocks 20, 40, 60, 70 and at most 0.009 under centring. With positions
held out the released Top-k code trails the dense input under z-scoring by 0.010, 0.020,
0.061, 0.077, more than under centring (0.011, 0.000, 0.013, 0.006) at blocks 60 and 70.

## Amendment 1. Site-disjoint validation block for position-held-out folds

Prediction: the block-60 medians change by less than 0.01. Outcome: four of the twelve level
medians changed by more than 0.01 (largest 0.060), and all twelve arms were identical in only
4 of 84 assays. The medians of the paired differences changed less (apparent encoding loss
under z-scoring 0.223 before, 0.201 after). The prediction failed. All position-held-out
results in the paper use the site-disjoint block, and the earlier values are in
`round3_numbers.txt`.

## E3. float32 repeat at blocks 20, 40, 70

| Criterion | Block 20 | Block 40 | Block 70 |
|---|---|---|---|
| At least 90% of float16 rare latents with identical support | 96.6% | 92.4% | 94.3% |
| Same sign of the z-scored comparisons in at least 80 of 84 assays (dense against pre-Top-k; Top-k against pre-Top-k) | 84, 83 | 81, **69** | 84, 82 |
| Medians under the selected convention within 0.005 | 0.0012 | **0.0163** | 0.0041 |

Block 40 failed two criteria. The median R2 of its pre-Top-k code under the selected
convention is 0.479 in float16 and 0.495 in float32; the paired change per assay has a median
absolute value of 0.0003, 9 of 84 assays change by more than 0.01, and the three median paired
differences agree within 0.0021. The decision rule asked for the failure to be reported in
the precision section of the paper. The paper as revised for length makes its float32
statements for block 60 only, so the failure is reported here and in `study19_numbers.txt`;
this is a departure from the rule.

## E4. k selected inside the folds (block 60)

| Prediction | Outcome | Held? |
|---|---|---|
| Under bounded conventions R2 rises with k up to the full code | It rises to a plateau at k = 512 to 1,024 and changes by at most 0.002 above 1,024 | Yes |
| Selected k is at least 1,024 in most folds | 40% of folds; 128 to 512 in 42% | No. The curve is flat above 256, so the selection is spread. |
| Nested-k code within the margin of the full code | -0.006, 90% interval -0.008 to -0.004 | Yes |
| Nested-k code does not exceed the dense input | Trails it by 0.015 [0.011, 0.021] | Yes |

The decision rule (intermediate sparsity better than both by more than the margin) was not
triggered.

## E5. Lasso and MLP on the L1 codes; a tuned MLP

| Prediction | Outcome | Held? |
|---|---|---|
| Under z-scoring the L1 code is far below the dense input with lasso | Dense minus code: +0.185 [0.132, 0.251], +0.210 [0.172, 0.276], +0.166 [0.140, 0.205] at layers 18, 24, 30 | Yes |
| A bounded convention removes most of the difference with lasso | Under centring: +0.027 [0.023, 0.034], +0.035 [0.026, 0.047], +0.018 [0.009, 0.030] | Yes |
| Under z-scoring the L1 code is far below the dense input with the MLP | Median R2 of the code -7.165, -8.956, -22.418 (256 hidden units); -0.197 at layer 24 with the wider grid | Yes |
| A bounded convention removes most of the difference with the MLP | Floor: gaps 0.121, 0.146, 0.177 (256 hidden units); 0.085 [0.059, 0.102] at layer 24 with the wider grid | Yes for the collapse. A gap of 0.09 to 0.18 remains. |
| Tuned MLP at block 60: no prediction | Wider grid, floor: dense minus pre-Top-k 0.048 [0.036, 0.058]; dense minus Top-k 0.074 [0.063, 0.091] | Not applicable |

Decision rule (revise the statement that equivalence holds for linear read-outs only if tuning
closes the gap): not triggered. The gap of the pre-Top-k code fell from 0.099 to 0.048 and
its interval stays above the margin of 0.0198.

Grid of the tuned MLP (Amendment 4). First grid: the largest weight decay was selected in 62%,
81%, 84% of the fits at block 60 (dense, pre-Top-k, Top-k) and in 68%, 88% at ESM-2 layer 24
(dense, L1 code). Wider grid: 18%, 60%, 43% and 17%, 70%. The wider grid still does not
bracket the selection for the SAE codes. It was not extended, because at a learning rate of
1e-3 a decoupled weight decay of 1,000 sets the weights to zero at each step.

Lasso convergence. The coordinate-descent path has a limit of 2,000 iterations per point.
Warnings that points of the path had reached the limit were seen in the L1 runs, and the logs
of the block-60 run had not kept them. The script was changed during the L1 runs to record,
for each fold, whether the selected point had stopped before the limit. Share of folds whose
selected point stopped before the limit: 100% for the z-scored codes, 83% to 100% for the
centred codes, 54% to 97% for the dense inputs. Under centring the smallest penalty of the path
was selected in 24%, 34%, 12% of the folds at block 60 (dense, pre-Top-k, Top-k) and in 3% to
13% at the ESM-2 layers. Three runs that were not in the preregistration were added to measure
the consequence. (1) Layer 24, 84 assays, limit 20,000: selected point converged in 98% to
100% of the folds; medians moved by 0.005 or less; dense - code 0.211 under z (0.210 before)
and 0.036 under centring (0.035 before). (2) Block 60, 21 assays (every fourth in sorted order,
outputs/lasso_sensitivity_assays.txt, fixed before the runs), limit 20,000, same path: no R2
changed by more than 0.0031. (3) The same 21 assays, limit 20,000, 26 penalties down to 1e-4 of
the largest: no fold at the smallest penalty; paired differences under centring 0.0106, 0.0269,
0.0287 against 0.0147, 0.0235, 0.0282 with the original settings on the same assays; median change
of each difference 0.0005 or less in absolute value, single assays up to 0.036. Under z the
pre-Top-k code changed with the longer path (median change over assays -0.029, 13 of 21 assays
by more than 0.005; dense - pre-Top-k 0.2282 to 0.2368, pre-Top-k - Top-k -0.1275 to -0.1449);
101 of its 105 folds selected the same path index and none a penalty below the original range,
so the change comes from the spacing of the 26 penalties. The fold record of block 60 comes
from a repeat of the run; that repeat reproduces R2 within 1e-6 except for the z-scored
pre-Top-k code (16 of 84 assays differ by more than 1e-6, two by more than 1e-3). The lasso
tolerance is 1e-3 on the scaled duality gap. The reported
tables keep the runs with the limit of 2,000 and 20 penalties. Numbers: outputs/study20_numbers.txt.

## E6. Two-objective ranking analysis (removed from the paper in the revision)

| Prediction | Outcome | Held? |
|---|---|---|
| Few or no rare latents among the members of the shared-positive and antagonistic groups | 1,097 of 2,704 members (40.6%) are nonzero on fewer than 1% of the training variants; by library 16.7% to 45.3% of the shared-positive and 0% to 90.6% of the antagonistic members | No |
| The primary comparison stays null under centring in all four libraries | Differences -1.46, -0.21, -0.62, -2.92 percentage points (KRAS, OXDA, PTEN, RBD); Holm p 0.19, 1.00, 1.00, 0.06. The 95% intervals of KRAS and RBD exclude zero on the negative side. | Yes after Holm correction. SAE-FeatureBoost is behind in every library. |
| The primary comparison stays null under the 25% floor in all four libraries | Differences +0.00, +0.42, -0.62, -1.04; Holm p 1.00 in each | Yes |

Reproduction check: the z-scored run through the new code path gives the 1,040 split-level
primary endpoints of the reported analysis exactly. Live latents per split are the same under
the three conventions. Amendment 2: no selected ridge penalty lies at an end of the grid under
any convention (share 0.000), so the wider grid was not run.

Decision rule (report a dependence on scaling if the comparison is positive and significant
after Holm correction under a bounded convention): not triggered.

## E7. InterProt Top-k SAEs (ESM-2 650M, layers 16, 24, 32)

Acceptance test of the forward pass: layer 24 before any probe (128 nonzero latents per token;
82% to 88% of the variance around the token mean explained). Layers 16 and 32 were tested
after their probes had been fitted, which departs from Amendment 3; they pass (128 nonzero
latents per token; 84% to 92%).

| Prediction | Outcome | Held? |
|---|---|---|
| Pre-Top-k code distorted under z-scoring | Median R2 0.046, 0.177, 0.240 under z-scoring; 0.481, 0.491, 0.510 selected | Yes |
| Clipping changes the released Top-k code by less than 0.005 | +0.003, +0.001, +0.003 | Yes |
| Gap to the dense input moves by a few hundredths | 0.057 to 0.030, 0.062 to 0.037, 0.066 to 0.027 | Yes |

Decision rule (change the title if clipping moves the released code by more than 0.05 or its
gap moves by more than 0.1): not triggered. The title is unchanged.

Also found: under the selected convention the pre-Top-k code is inside the equivalence margin
at layers 24 and 32 and not at layer 16 (90% interval 0.011 to 0.021). With positions held out
the released code trails the dense input under z-scoring by 0.011, 0.000, 0.099 and under
centring by -0.002, -0.006, 0.005. At layer 32 the gap moves by 0.094 between z-scoring and centring
and from 0.099 to 0.015 between z-scoring and the selected convention. Both are below the 0.1
of the decision rule, which did not name a fold design; this is the case closest to the
threshold; the Results give the gap under z-scoring.
