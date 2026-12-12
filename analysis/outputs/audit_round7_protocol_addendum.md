# Addendum to the protocol of the wider audit: the rest of the frame (written before the reading)

`audit_round6_protocol.md` fixed the sampling frame: the 330 entries that Semantic Scholar
listed on 2026-12-11 as citing one of the three SAE releases. In round 6 a keyword screen
decided which entries were read, which was a departure from that protocol: 76 entries were
read, 30 were set aside on title and abstract as not concerning a model of biological
sequences, structures, cells or molecules, two had been audited in the manuscript, and 222
were not read (206 without an SAE term in title or abstract, 16 without an abstract in the
index). This addendum removes the departure. The protocol itself is not edited.

What had been seen when this was written. The records of round 6. Of the 28 entries without
an SAE term or without an abstract that were read in round 6, 23 do not use an SAE, two are
further versions of other entries, one has no supervised read-out on SAE latents, one could
not be decided, and one has a read-out with public code. None of the 222 entries had been
opened.

Reading. Each of the 222 entries is read with the brief of round 6
(`audit_round6_brief.md`). Because the title and abstract of these entries do not name a
sparse autoencoder, the decision whether the work trains or uses one is taken from the
full text and, where there is one, the repository. An entry whose full text cannot be
obtained from two sources is recorded as not resolved.

Second reading. Every pipeline for which the first reading reports a supervised read-out on
SAE latents with public code is read a second time by the author's assistant at the
repository lines given, at a pinned commit, before it enters a table. Classes, recorded
fields and the definition of an exposed pipeline are those of the protocol.

Re-runs. A newly found pipeline that standardizes each SAE latent before a linear or
logistic model, and whose data are public, is re-run with the published scaling, with
held-out values clipped to the fitting range, with centring only and without scaling,
under a dated note of its own written before the run. If it cannot be re-run the reason is
stated. Pipelines with another read-out or another scaling are tabulated and not re-run.

Reporting. The counts of the manuscript are given for the whole frame: entries read,
entries set aside on title and abstract, entries not resolved, works that use an SAE, works
with a read-out, pipelines with code read, and the scaling of each. No prediction is made.
The result is reported whatever its direction.

Timestamp (UTC): 2026-12-12T04:24:51Z
