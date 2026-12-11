# Outcomes of the round-5 analyses against the plan

The plan is `prereg_round5.md` (timestamp 2026-12-10T22:40:07Z, written before any probe
of B1 or B3 was fitted; the bin counts of B1 had been inspected on three assays from the
activations alone, as the plan records). This file lists what was found, prediction by prediction, and every
departure from the plan. Numbers are in `round5_ordering.txt` (A1) and `round5_numbers.txt`
(B1, B3). The full runs started at 2026-12-10T23:36:36Z and ended at 2026-12-11T01:44:30Z.

## A1. Ordering of the ten released codes (no prediction)

Stored per-assay R2 under random folds, 84 assays. No probe was fitted. The plan records
that this analysis had been computed once before the plan was written.

- Medians under z-scoring: L1 codes -0.022 to 0.057 (ranks 8 to 10); Top-k codes 0.421 to
  0.447. Under the selected convention the ten medians lie between 0.452 and 0.502 and the
  L1 code of layer 30 is first.
- Kendall tau between the orderings under z-scoring and the selected convention: +0.022
  [-0.333, +0.378]; 22 of 45 pairs change order by medians [14, 30], 17 of 45 by majority
  of assays [13, 20]. Centring against the selected convention: tau +0.778 [+0.378,
  +0.911], 5 of 45 pairs.
- The best code of an assay differs in 53 of 84 assays (63.1% [52.4, 73.5]). It is an L1
  code in 1 of 84 assays under z-scoring and in 31 of 84 under the selected convention
  (36.9% [26.2, 48.1]).
- Loss in R2 under the selected convention from choosing the code of each assay by its
  z-scored R2: median 0.0061 [0.0006, 0.0126], mean 0.0127, largest 0.142.

## B1. Magnitude of the rare latents of the released L1 codes

Checks before the full run (three pilot assays, 5 threads): the centring arm equals the
stored values of study 15 within 8.4e-7 and the clipping arms within 5e-7; with a permuted
outcome the largest R2 of a bounded arm was -0.000. In the full run the centring arm equals
study 15 within 1.8e-6 and the clipping arms within 2.9e-6 on every assay.

Recovery from clipping (arm minus z-scoring, median over 84 assays), layers 18, 24, 30:

| Latents clipped | Layer 18 | Layer 24 | Layer 30 |
|---|---|---|---|
| all rare | +0.364 | +0.314 | +0.471 |
| rare, ratio below 0.01 | +0.257 | +0.207 | +0.310 |
| rare, ratio 0.01 to 0.1 | +0.005 | +0.009 | +0.009 |
| rare, ratio 0.1 to 1 | +0.000 | -0.001 | -0.000 |
| rare, ratio 1 or more | +0.000 | -0.000 | -0.000 |
| rare, ratio below 0.1 | +0.339 | +0.296 | +0.429 |
| rare, ratio below 1 | +0.364 | +0.316 | +0.470 |
| all common | -0.000 | -0.001 | -0.001 |

- P1 (rare latents with ratio below 0.1 recover at least half of the all-rare recovery at
  each layer): holds. Shares 0.930 [0.774, 1.001], 0.941 [0.858, 0.990], 0.910 [0.826,
  0.981].
- P2 (rare latents with ratio of 1 or more recover less than a quarter): holds. Shares
  0.000, -0.000, -0.001.
- P3 (clipping the common latents of any bin changes the median R2 by less than 0.01):
  holds. Largest change 0.0002, 0.0003, 0.0007.
- P4 (the threshold arm under z-scoring recovers less than clipping all rare latents at
  every threshold): holds. Clipping all rare latents is ahead of the threshold arm by
  0.233, 0.087, 0.025 at layer 18 (thresholds 0.001, 0.01, 0.1), by 0.202, 0.106, 0.022 at
  layer 24, and by 0.239, 0.096, 0.031 at layer 30.
- Decision rule: first branch. P1 holds at the three layers, so the manuscript defines a
  weakly active latent as one whose largest activation in the fitting rows is below one
  tenth of the median nonzero activation of the code. The title keeps "weakly active".

Other values reported:
- Threshold arm at 0.1 times the median: median R2 under z-scoring 0.429, 0.411, 0.439;
  under centring the threshold changes the median R2 by 0.0001 or less.
- Share of the latents of a rare cell with a held-out value above the fitting maximum:
  24% to 31% in every cell. Median factor above the maximum: 17.0, 19.5, 24.4 in the lowest
  bin; 2.4, 2.6, 3.0 in the second; 1.4, 1.3, 1.4 in the third; 1.1, 1.1, 1.2 in the highest.
- The recoveries of single cells do not sum to the recovery of their union (0.257 and
  0.005 against 0.339 at layer 18).

## B3. Fitting-size curve

Checks before the full run (three pilot assays, 5 threads): the full-size centring arm
equals the stored values of studies 13 and 15 within 1.7e-6 and the selected arm within
1.7e-6; with a permuted outcome the largest R2 of a bounded arm was -0.001 at the full
size and -0.004 at 96 rows. In the full run the full-size centring arm equals the stored
values within 1e-5 on every assay.

Seven assays have fewer than 384 rows outside a test fold; the 384-row values use 77
assays. Fitting rows per size: 40, 81, 163, 326; validation rows: 8, 15, 29, 58.

L1 code of ESM-2 layer 24, dense input minus code (median, 95% interval):

| Rows | z-scoring | centring | selected | clipped minus z (code) |
|---|---|---|---|---|
| 48 | +3.389 [+2.210, +5.670] | +0.006 [-0.002, +0.020] | +0.218 [+0.133, +0.345] | +3.411 |
| 96 | +1.177 [+0.830, +2.758] | +0.018 [+0.008, +0.032] | +0.091 [+0.071, +0.128] | +1.194 |
| 192 | +1.659 [+0.946, +2.875] | +0.021 [+0.009, +0.029] | +0.053 [+0.039, +0.071] | +1.581 |
| 384 | +0.928 [+0.595, +2.496] | +0.025 [+0.015, +0.032] | +0.036 [+0.031, +0.047] | +0.914 |
| all | +0.389 [+0.318, +0.564] | +0.038 [+0.026, +0.044] | +0.036 [+0.023, +0.046] | +0.319 |

- P5 (L1 code: the median gap under z-scoring at 96 rows is larger than at the full size):
  holds, 1.177 against 0.389.
- P6 (L1 code: the median gap under the selected convention is within 0.02 of its
  full-size value at every size): fails at 48 and 96 rows. Difference of the median gaps:
  +0.182, +0.055, +0.017, -0.000 at 48, 96, 192, 384 rows. Paired per assay: +0.182,
  +0.044, +0.027, +0.004. Under the paired reading the prediction also fails at 192 rows.
  The convention selected was z-scoring in 15.6%, 11.5%, 5.3%, 2.9% of the folds at the
  four reduced sizes and in 1.4% at the full size. The selected code is below the centred
  code by 0.197, 0.073, 0.024, 0.008 at the reduced sizes and within 0.001 at the full size.
- P7 (released Top-k code: clipping changes the median R2 by less than 0.005 at every
  size): fails. Paired change +0.011, +0.009, +0.006, +0.004 at 48, 96, 192, 384 rows and
  +0.001 at the full size. Difference of the medians: +0.012, +0.021, +0.015, +0.012 and
  -0.000. Every paired value and interval is below the margin of 0.0198.
- Decision rule: the z-scored gap of the L1 code exceeds the margin of 0.0198 at every
  size, with every interval above it. The abstract and the Conclusions give the gap at 96
  rows (1.18) and at the full size (0.39). No size is below the margin, so the
  recommendation is not limited by size. The gap is larger at every reduced size than at
  the full size (paired +2.286, +0.493, +0.699, +0.227 at 48 to 384 rows) and is not
  monotone in the size (1.659 at 192 rows, 1.177 at 96). Because P6 failed, the text adds
  that below about 200 fitting variants a fixed bounded convention is used in place of a
  convention selected on validation.

Pre-Top-k code of block 60 (no prediction): gap under z-scoring 3.397, 2.076, 1.710, 1.145
at 48 to 384 rows and 0.295 at the full size; under the selected convention 0.223, 0.073,
0.026, 0.016, 0.007.

## Departures from the plan

1. Before the plan was written, the bin counts of B1 had been inspected on three pilot
   assays from the activations alone (no outcome data, no probe). The plan records this.
2. A first draft of the design described the B3 diagnostic as the latents that are nonzero in
   held-out rows and zero in every fitting row. Such latents are excluded from the fit.
   The plan therefore also records the live latents, the latents nonzero on exactly one
   fitting row, and the largest standardized test value. The ESI reports the second, and
   the summary file gives all three.
3. The z-scored arms are ill-conditioned for the L1 codes and depend on the number of
   threads. Study 15 ran with 6 threads and these runs with 5. The z arm of B1 differs
   from the stored value by more than 0.01 on one assay at layer 24 (R2 -11.108 against
   -10.980) and on one at layer 30 (-0.216 against -0.203); the medians differ by 5e-5 or
   less at every layer. The plan exempts z-scored arms from the 1e-5 criterion.
4. P6 and P7 are worded as statements about a median (a difference of medians) and can
   also be read as medians of paired differences, the statistic of the rest of the paper.
   Both readings are given above, and the manuscript gives both. Both predictions fail
   under either reading; the sizes differ. P6: 48 and 96 rows by the wording of the plan,
   and also 192 rows in the paired reading. P7: the four reduced sizes by the wording of
   the plan (0.021 at 96 rows is above the margin of 0.0198), and 48 to 192 rows in the
   paired reading, where every value and interval is below the margin.
5. The share of folds in which each convention was selected, the contrast of the selected
   against the centred code, and the gap under clipping were added to the summary after
   P6 was seen to fail, to explain the failure. They are descriptive and carry no
   prediction.
6. The summary and the table of B3 give the gap under centring, which the plan listed
   among the conventions run but not among the quantities to report.
