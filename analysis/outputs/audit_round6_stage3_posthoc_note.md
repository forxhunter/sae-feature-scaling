# Post hoc arms for run A (written after run A and before these arms were run)

Run A gave an outcome that the note of the third stage did not anticipate. Prediction (1)
failed: 211 to 217 of the 16,384 mean-pooled latents (1.3%) are nonzero in fewer than 1%
of the training proteins, against a predicted 30% or more. Prediction (2) held: clipping
raises the top-1 accuracy of the standardized magnitudes on the seed-42 split by 1.54
points, and by 0.62 to 1.75 points on the four other splits. The largest standardized
held-out value is in the thousands. So the gain from clipping is not explained by the
count of rare latents alone.

Two arms are added to separate the latents by frequency. "std_clip_rare" clips the
standardized held-out values of the latents that are nonzero in fewer than 1% of the
training proteins and leaves the others; "std_clip_common" clips the others and leaves
those. Also recorded, without a fit: for the held-out values that lie outside the fitting
range, how many belong to latents below 1%, and the same for the values above 62.3
(the largest standardized value a latent can take in 3,886 training proteins). Five splits
of the padded pooling. If "std_clip_rare" gives the accuracy of full clipping, the effect
is the rare-latent effect of the main text; if "std_clip_common" does, it is an effect of
out-of-range values of frequent latents; a split between the two is reported as such.

Timestamp (UTC): 2026-12-11T20:27:29Z
