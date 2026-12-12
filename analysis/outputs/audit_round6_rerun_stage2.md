# Stage 2 of the re-run (written after stage 1 and before any layer-60 feature was computed)

Stage 1 (`outputs/audit6_np_numbers.txt`). The re-run reproduced the published test
accuracy of the layer-18 classifier (mean absolute difference per fold 0.03 points at
N = 320). Clipping changed the mean test accuracy at N = 320 by +0.003 points, so the
prediction of `audit_round6_rerun_plan.md` held. Centring changed it by +0.43 points
(range over folds -0.18 to +1.54), which is above the 0.2 points that the plan set as the
condition for stage 2. Stage 2 is therefore run.

Features. ESMC-6B (revision 45b0fa5d) and the layer-60 SAE of
`biohub/ESMC-6B-sae-k64-codebook16384` (revision 95670cd7), the revisions pinned by the
published code, from the local copies used for the manuscript. bfloat16, the default of
the published script. No truncation. The code of each residue is the top 64 of the
rectified pre-activations; features are the maximum over the residues of a sequence. The
published script uses the model classes of the Biohub `esm` build with the SAE attached
to the model; this re-run applies the same weights with the forward pass used for the
manuscript. The two are not guaranteed to agree to the last bit, and the published
script itself notes that batching changes the top-k selection slightly.

Ranking and models. As in `rank_features_l60.py` and `train_log_reg_l60.py`: thresholds
are the published fractions of each latent's maximum over all training sequences, the
ranking of a held-out fold uses the other nine, and the model is `StandardScaler` followed
by `LogisticRegression` with the published settings. N = 50, 320, 540 and 1,000 and the N
with the highest published validation accuracy of each fold. Arms as in stage 1.

Reproduction check. Mean absolute difference per fold to the published layer-60 test
accuracy at N = 540 of at most 0.5 points; otherwise the difference is reported and the
arms are described as our reconstruction.

Reported. The quantities of stage 1 for layer 60, and the paired difference over the ten
folds between the layer-60 classifier at N = 540 and the layer-18 classifier at N = 320
(published: +0.78 points) under each arm. No prediction is made about its direction.

Timestamp (UTC): 2026-12-11T17:40:56Z
