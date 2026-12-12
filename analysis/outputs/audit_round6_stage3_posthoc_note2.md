# Second post hoc note for run A: the concatenated input, and the frequency of the latents
# with extreme held-out values (written before these fits were run)

An independent reading of the text on run A pointed out two gaps.

1. The published study has three SAE inputs, and run A covered two. The third
   concatenates the binary input with the standardized magnitudes (32,768 columns). It has
   the highest published top-1 accuracy, 0.8563, and it is the input that the text of the
   study discusses. In the published code its scaler is fitted on all proteins before the
   split (`poc/benchmark_microbial.py`, lines 184-186), so its held-out standardized values
   lie inside the fitting range. The magnitudes alone (0.8337) are scaled with a scaler
   fitted on the training proteins.

   Arms, five splits of the padded pooling, classifier as published:
   - comb_all: binary block and magnitudes standardized on all proteins (as published);
   - comb_train: the same with the scaler fitted on the training proteins only;
   - comb_train_clip: comb_train with the held-out standardized values clipped to the
     range of the fitting values.

   Predictions, written before any of these fits:
   (a) comb_all on the seed-42 split is within 0.02 of the published 0.8563;
   (b) comb_train is below comb_all in top-1 accuracy on the seed-42 split (low
       confidence: the binary block is not affected and may dominate);
   (c) comb_train_clip is within 0.5 points of comb_all on the seed-42 split;
   (d) the published lead of the concatenated input over the magnitudes alone (2.26
       points) is below 1 point, on the mean of five splits, when the magnitudes alone are
       clipped (comb_all minus std_clip of run A; low confidence).

2. The first post hoc note split the latents at 1% of the training proteins. To describe
   the latents at or above 1% that have a standardized held-out value above the largest
   value attainable in the training set, the following are recorded for each split,
   without a fit and without a prediction: their number, the median share of training
   proteins in which they are nonzero, the share of them below 5% and below 10%, the same
   shares among all latents at or above 1%, and the median and quartiles of the ratio of
   the held-out value to the largest fitting value of the latent.

Results are reported whatever their direction.

Timestamp (UTC): 2026-12-11T21:20:32Z
