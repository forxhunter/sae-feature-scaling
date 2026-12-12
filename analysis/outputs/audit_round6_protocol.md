# Protocol for the wider audit of published pipelines (written before the search)

Purpose. The audit in the manuscript covers the public code of five cited studies. This
protocol fixes a sampling frame, inclusion rules and a classification before the wider
search is run, so that the number of pipelines inspected and the number that standardize
an unpooled SAE code can be reported with a denominator. No prediction is made and no
test is added. The result is reported whatever its direction.

What had been seen when this was written: the five pipelines of the manuscript (one
standardizes sequence-pooled codes; three fit probes on unscaled latents; one release has
no regression probe and rescales by a fixed maximum). No other repository had been
inspected for its scaling.

Sampling frame. Every work listed by Semantic Scholar as citing one of the three SAE
releases evaluated in the manuscript (InterPLM, InterProt, and the ESMC-6B SAEs), as
returned by the Graph API on the day of the search. The five studies already audited stay
in the table whether or not they are in the frame. Works found outside the frame during
the search are listed separately and marked as such.

Inclusion. A work is included if (a) it trains or uses a sparse autoencoder or transcoder
on a model of biological sequences or structures, (b) it fits a supervised read-out
(linear or logistic regression, lasso, ridge, an MLP, a tree model) that takes SAE latents
as input, and (c) the code of that read-out is public. Works that meet (a) and (b) without
public code are counted and listed as not inspectable.

Recorded for each included work, from the repository at a pinned commit, with file and
line: the model and SAE type; whether the read-out takes latents per residue or token, or
pooled over the sequence; the read-out; the scaling applied to the latents before it
(none, a fixed rescaling, per-feature standardization with statistics of the fitting data,
or another normalization, named); and whether held-out values are bounded.

Classification. A pipeline is called exposed if per-feature standardization with fitting
statistics is applied to unpooled SAE latents before a supervised read-out and held-out
values are not bounded. Standardization of pooled latents is recorded separately, as for
the pipeline already re-run.

What follows from the outcome.
- If an exposed pipeline is found and its data and code allow it, the read-out is re-run
  with and without clipping of held-out values to the fitting range, changing nothing
  else, and the change in the comparison reported by that work is given. If a re-run is
  not possible the reason is stated.
- If none is found, the manuscript gives the number of works in the frame, the number
  included, the number inspected, and states that none is exposed.
- Every positive classification is checked a second time by reading the cited lines at
  the pinned commit before it enters the text.

Timestamp (UTC): 2026-12-11T16:25:38Z
