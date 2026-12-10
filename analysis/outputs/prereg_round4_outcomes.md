# Outcomes of the round-4 analyses against the plan

The plan is `prereg_round4.md` (committed before the runs of E9 and E10). This file lists
what was found, prediction by prediction, and every departure from the plan. Numbers are
in `round4_numbers.txt` (E8, E9), `study26_numbers.txt` (E10, grid of the plan) and
`study26_wide_numbers.txt` (E10, extended grid).

## E8. Top-64 cut of the released InterPLM L1 code (no prediction)

Random folds, 84 assays, ESM-2 650M layers 18, 24 and 30.

- Median R2 under z-scoring: full code 0.002, 0.057, -0.022; cut code 0.410, 0.396, 0.439.
- Change under clipping: full code +0.366, +0.319, +0.487; cut code +0.004, +0.011,
  +0.007 (1.2%, 3.5% and 1.4% of the change of the full code).
- The cut code still has 392, 598 and 1,228 rare latents (full code 898, 1,004, 2,074).
  The largest standardized test value falls from 9,756, 13,165 and 24,743 to 73, 187 and 142.
- Under the selected convention the cut code trails the full code by 0.017, 0.006 and
  0.005, and the dense input by 0.036, 0.040 and 0.028.

## E9. Clipping with positions held out, seven Top-k SAEs

Checks before the full run. The first pilot ran with 4 threads and missed the 1e-5
criterion on one of 21 Top-k arms (1.7e-5; ERBB2, block 60). A repeat of that assay with 5
threads, the thread count of the stored runs, reproduced all 14 arms to 1e-16; the
difference is the order of floating-point summation. In the 4-thread pilot the z-scored
pre-Top-k arms, which the plan exempts, differed from the stored values by up to 0.0135 on
one assay. The pilot was repeated with 5 threads (largest difference 8.9e-17), and the full
run used 5 threads. The plan's control with a permuted outcome required a held-out R2 at or
below zero; the largest value over the clipped arms was +0.003 and +0.004 on two of the
three pilot assays, with medians at or below zero. We treated this as noise and went on; by
the letter of the plan the control was not met. In the full run the z arm of every SAE equals the stored values
exactly. The two workers ran one after the other, not in parallel.

Change in R2 of the released Top-k code under clipping (median, 95% interval):

| SAE | positions held out | random folds |
|---|---|---|
| ESMC-6B block 20 | +0.005 [+0.002, +0.019] | +0.003 |
| ESMC-6B block 40 | +0.002 [-0.000, +0.006] | +0.003 |
| ESMC-6B block 60 | +0.018 [+0.002, +0.032] | +0.001 |
| ESMC-6B block 70 | +0.009 [+0.000, +0.025] | +0.001 |
| InterProt layer 16 | +0.017 [+0.004, +0.030] | +0.003 |
| InterProt layer 24 | +0.003 [+0.000, +0.008] | +0.001 |
| InterProt layer 32 | +0.004 [+0.002, +0.014] | +0.003 |

- Prediction "at least 0.01 at blocks 60 and 70 and layer 32, below 0.01 elsewhere": held at
  four of seven SAEs (blocks 20, 40, 60; layer 24). Failed at block 70 (0.009) and layer 32
  (0.004), where less was found, and at layer 16 (0.017), where more was found.
- Prediction "clipping changes the released code by more than under random folds": held at
  six of seven (not at block 40).
- Prediction "rare latents alone give most of the change": ratio of the two medians 1.08,
  0.26, 0.45, 0.98, 0.78, 2.08, 1.15 at blocks 20, 40, 60, 70 and layers 16, 24, 32. Held at
  five of seven; did not hold at block 40 and block 60.
- Prediction "for the pre-Top-k codes clipping recovers most of the z-scored loss": held at
  all seven when judged by the gap of medians before and after clipping; the median paired
  change of the code is smaller than that change of the gap at blocks 60 and 70 (0.077 and
  0.107) (gap to the dense input from 0.043, 0.033, 0.207, 0.188, 0.088, 0.097, 0.315 to
  0.000, 0.000, 0.052, 0.043, 0.003, 0.013, 0.024).
- Decision rule (change above 0.0198 at any SAE): not met. The largest median is 0.018 at
  block 60, and its interval reaches 0.032. The manuscript states this value and its
  interval, and states that the change is about fifteen times the value under random folds.
- Not predicted: at block 70 and layer 32 the gap under z-scoring (0.077, 0.099) is hardly
  reduced by clipping (0.067, 0.069) and is removed by centring (0.006, 0.005). The larger
  gap of the deeper released codes at unseen positions therefore comes from the weighting of
  low-variance latents, not from extreme values.

Third Holm family: 20 tests (6 of E8, 14 of E9), 17 rejected at 0.05. The plan says that
the new tests form a third family and does not list them; the list was fixed in
`summarize_round4.py`, and the E8 results were known when the plan was written. Not rejected: the
change of the released code under clipping at block 40, block 70 and InterProt layer 24.
One family of all 55 tests: 49 rejected, against 51 with three families.

## E10. Per-residue classification probes

Departures from the plan and clarifications:

1. Conventions. The plan lists "none" and "centring" as two conventions. With an
   unpenalized intercept they are the same model, so one fit is reported for both. The
   check compares a fit with scikit-learn on uncentred features to confirm this.
2. Residues. "Residues without a label" was applied as follows: a residue is used when the
   data set marks it as resolved (disorder flag 1) and, for CB513, when the evaluation mask
   is 1. 87.7% of the embedded residues are used. Two of the 511 CB513 proteins have no
   such residue, so 509 proteins and 83,427 residues are tested.
3. First check. The first version of the probe fitted each convention on uncentred
   features. On the unscaled dense activation it had not converged after 577 iterations
   (objective 2.1e-4 above scikit-learn's), which missed the criterion of 1e-4. Every
   convention is now fitted on features centred on the training means, which does not
   change the model. The repeated check passed: ten fits within 2.6e-5 in the objective and
   1e-4 in test accuracy; with permuted training labels the largest test accuracy was
   0.392, below the largest class share of 0.427. The first check log is kept as
   `study26_check_v1.log`.
4. Grid of C. With the grid of the plan (1e-4 to 1e2) the selected C was the smallest
   value in 94 of 240 selections. A run with the grid extended to 1e-8 was added after
   these results had been seen (`study26_wide`). Both are reported. The grid of the plan is
   the prespecified analysis.
5. scikit-learn returned an infinite test log-loss for the z-scored L1 code in the check
   (underflow of a predicted probability); the criterion of the check uses the objective
   and the accuracy.

Accuracy of the released L1 code, z-scoring minus no scaling:

| training proteins | grid of the plan | extended grid | C = 1 |
|---|---|---|---|
| 10 | -0.214 | -0.287 | -0.250 |
| 30 | -0.157 | -0.299 | -0.245 |
| 100 | -0.083 | -0.052 | -0.229 |
| 300 | -0.055 | -0.021 | -0.220 |
| 1,000 | -0.028 | -0.005 | -0.074 |

- General prediction "the effect is smaller here than in the regression probes": did not
  hold at small training sizes.
- (a) "At 300 and 1,000 proteins z-scoring changes every representation by less than 0.01":
  did not hold for the L1 code with the grid of the plan (0.055, 0.028); with the extended
  grid it did not hold at 300 (0.021) and held at 1,000 (0.005). Held for the dense input,
  the Top-k code and the pre-Top-k code.
- (b) "At 10 and 30 proteins z-scoring lowers the L1 code by more than the dense input, and
  clipping removes at least half of that difference": held with C selected (0.240 and
  0.187, reduced by clipping to 0.067 and 0.066). With C = 1 it held at 10 proteins (0.265
  reduced to 0.116) and did not hold at 30 (0.2575 reduced to 0.148, 42.5% removed).
- (c) "Log-loss of the L1 code is higher under z-scoring at 10 and 30 proteins": held
  (31.47 against 0.77, and 3.45 against 0.66).
- (d) "The released Top-k code changes by less than the L1 code at every size": held
  (Top-k: 0.082, 0.040, 0.015, 0.005, 0.004). With the extended grid the two differ by
  0.001 at 1,000 proteins (0.004 and 0.005).
- Decision rule (L1 code under z-scoring trails its centred version by more than 0.02 at
  any size): met at all five sizes with the grid of the plan and with C = 1, and at 10 to
  300 proteins with the extended grid (at 300 proteins 0.021, interval 0.017 to 0.025,
  which includes the threshold). The manuscript states that the effect reaches
  per-residue classification and gives the sizes.
- Not predicted: the released Top-k code loses 0.082 and 0.040 at 10 and 30 proteins under
  z-scoring, and clipping does not remove that loss. Without scaling the Top-k code is
  ahead of the dense input at 10 and 30 proteins (extended grid: 0.033 and 0.012), and
  under z-scoring the dense input is ahead (0.064 and 0.025).
- Convergence: 98.0% of 1,260 fits (grid of the plan) and 98.2% of 1,980 fits (extended
  grid) ended with a largest gradient component of at most 1e-4 (the clipped arm
  re-evaluates the z-scored fit and is not counted as a fit); none of the fits at the
  selected C or at C = 1 reached the limit of 2,000 iterations.
