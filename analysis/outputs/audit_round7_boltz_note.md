# Round 7, stage B1: settings of the Boltz-1 rebuild, written before the main extraction

This note adds to `audit_round7_plan.md`, which is not edited. It fixes three settings that
the plan left open.

## What had been run when this was written

- MSA retrieval from the public ColabFold server: 170 of the 486 proteins processed.
- The rebuild of the labels (secondary structure and the 12 SwissProt concepts).
- Two pilots on the first ten proteins of the list, with one and with three recycling
  steps, each limited to 11.5 GiB of GPU memory.

No probe has been fitted and no SAE has been applied to any activation.

## Pilot results

- Four of the ten proteins ran within 11.5 GiB (lengths 115, 290, 433 and 563 residues, MSA
  depth 42 to 2,207 sequences, peak memory 2.4 to 5.4 GiB, 0.5 to 21 s each with one
  recycling step). Six ran out of memory (lengths 472 to 965, MSA depth 4,329 to 8,192).
- For the four proteins the activations of recycle index 0 and 1 at layers 20 and 47 are
  identical with one and with three recycling steps (largest absolute difference 0).

## Settings fixed here

1. Recycling. By the rule of the plan the main run uses one recycling step and stores the
   activations of recycle index 1.
2. MSA depth. boltz 2.2.1 stores up to 8,192 sequences per MSA, and its command line by
   default gives the MSA module a random subset of 1,024 of them. The audited repository
   runs Boltz-1 through a fork whose calls take the arguments of the first Boltz-1 releases
   (`steering/boltz_causal/boltz_runtime.py` at commit 3f99955: `process_inputs` without
   `max_msa_seqs`, `Boltz1.load_from_checkpoint` without MSA arguments). In the releases
   v0.3.0, v0.4.0 and v1.0.0 of Boltz, `process_inputs` reads at most 4,096 sequences per
   MSA and the model has no subsampling. The main run gives the model the first 4,096
   sequences of each MSA and does not subsample, which also makes the activations
   deterministic. The settings of the authors' own extraction are not public, so this is
   the closest setting that we can justify and not a known match.
3. Memory. The GPU is shared. A first pass runs with a limit of 11.5 GiB. Proteins that run
   out of memory are retried in later passes with a larger limit, up to what the card
   allows. A protein that does not fit is reported as not processed.

## Criteria

The reproduction criteria and the predictions a to c of the plan are unchanged. They are
evaluated on the proteins processed, and the number of proteins and residues per concept
set is reported beside the committed numbers (393 proteins and 154,299 residues for
secondary structure, 99 proteins and 44,968 residues for the SwissProt concepts). The four
pilot proteins that ran are processed again in the main run with the same settings.

Timestamp (UTC): 2026-12-12T05:11:41Z
