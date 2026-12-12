# Post hoc diagnostic for the re-run (written after stages 1 and 2, before this diagnostic was run)

Stages 1 and 2 show that dividing each latent by its standard deviation lowers the test
accuracy of the layer-18 classifier and leaves the layer-60 classifier unchanged, and that
clipping does not change either. The plans did not anticipate this. Two explanations are
considered. (a) Penalty strength: the published model has a fixed L2 penalty (C = 1), and
dividing latents of small spread by their standard deviation enlarges all features, which
weakens the penalty. (b) Reweighting: standardization gives every latent the same spread
and so raises the influence of latents with small spread relative to the others.

Diagnostic. One more arm, "gscale": the latents are centred and all divided by one number,
the median fitting standard deviation of the selected latents. It changes the penalty
strength as standardization does on the median latent and does not reweight latents
against each other. The training accuracy and the median standard deviation of the
selected latents are also recorded. Latent counts: 320 and 1,000 (layer 18), 540 and
1,000 (layer 60).

Reading. If "gscale" gives the accuracy of the published scaling, (a) accounts for the
difference; if it gives the accuracy of centring, (b) does; anything between is reported
as such. This analysis is post hoc and is labelled so wherever it is reported.

Timestamp (UTC): 2026-12-11T18:19:03Z
