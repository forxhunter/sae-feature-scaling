# Round 7: clipping of every column in the low-N re-run, written before the run

This note adds to `audit_round7_plan.md`, which is not edited.

## Why

The re-run of the low-N fitness probes (`study18_lownsae.py`, October 2026) has an arm
`clip_rare`. It clips the standardized held-out values of the rare columns only: columns
that differ from their minimum in at most max(1, int(0.01 n)) training rows. The five
re-runs of the audit stages clip every column. An independent reading of the round-7 text
on 2026-12-12 found that the summary table and the summary figure show the `clip_rare`
arm of the low-N re-run under the heading of the other five. This run adds the arm that
the heading describes.

## What is known

- From the October run: the mean lead of the SAE probe over the probe on the fine-tuned
  ESM-2 embedding (test Spearman, mean over 30 cells of six data sets and five training
  sizes, nine runs per cell) is 0.023 with the published standardization and 0.023 with
  `clip_rare`; the largest change of a cell is 0.005. With centring the lead is 0.003.
- Nothing has been computed with every column clipped.

## Run

`audit7_lown_clip.py` reads the stored representations of the October run
(`outputs/lownsae/*_ft.npy`, `*_sae.npy`, `*_y.npy`) and repeats its splits with the same
random streams: hold-out of 10%, training sizes 6, 8, 24, 96 and 384, three seeds and
three reruns, 10% of the training rows for the choice of the ridge penalty, the same
penalty grid. Two arms:

- `standard`: the published scaling. Check: its test Spearman must equal the stored value
  of the October run in every run (largest absolute difference below 1e-9). If it does
  not, the run is stopped and nothing is reported from it.
- `clip_all`: the same scaler, with the standardized values of the validation and test
  rows clipped to the range of the standardized training rows, in every column.

Recorded per run: the share of standardized test values outside the training range.

## Prediction

The mean lead of the SAE probe changes by less than 0.01 in absolute value under
`clip_all`. Confidence is low. At training sizes 6 and 8 the range of a column is the
range of five and seven rows, so that clipping truncates ordinary variation in both
representations, and the effect on their difference is not known.

Reported whatever the outcome: the mean test Spearman of each probe at each training
size under both arms, and the lead at each size.

## Rule for the text

The low-N row of the summary table and of the summary figure shows `clip_all`. If the
prediction holds, the pipeline is counted among those that clipping does not change. If
it fails, the text says that clipping changed its metric and gives the values by training
size. The result with `clip_rare` stays in the ESI in both cases.

Timestamp (UTC): 2026-12-12T12:05:59Z
