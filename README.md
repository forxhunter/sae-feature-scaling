# Feature scaling and linear-probe evaluation of protein sparse autoencoders

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.txt)

Code and results for the manuscript *Feature Scaling Distorts Linear-Probe Evaluation of
Protein Sparse Autoencoder Codes That Keep Weakly Active Rare Latents* (Tianyu Wu). The
repository holds the analysis code, the per-assay results and the summary files that the
reported numbers are taken from. The manuscript is not part of it.

## What the study measures

A linear probe is often used to compare a sparse autoencoder (SAE) code with the dense
activation it encodes. The comparison depends on how the probe inputs are scaled.
Per-feature standardization gives extreme values to latents that are nonzero on about one
fitting variant, and a ridge probe is then dominated by those values. Ten released
protein SAEs from three releases were evaluated with ridge probes on 84 ProteinGym assays
from 73 proteins, under twelve scaling conventions.

Median held-out R2 gap between the dense activation and the SAE code:

| Code | Per-feature z-scoring | Scaling selected on validation |
|---|---|---|
| InterPLM L1 code, ESM-2 650M layer 18 | 0.454 | 0.021 |
| InterPLM L1 code, layer 24 | 0.389 | 0.036 |
| InterPLM L1 code, layer 30 | 0.535 | 0.020 |
| InterPLM L1 code cut to 64 latents per residue, layers 18 / 24 / 30 | 0.064 / 0.086 / 0.070 | 0.036 / 0.040 / 0.028 |
| ESMC-6B block 60, pre-Top-k code | 0.295 | 0.007 |
| ESMC-6B block 60, released Top-k code | 0.059 | 0.038 |
| InterProt Top-k code, ESM-2 650M layer 16 | 0.057 | 0.030 |
| InterProt Top-k code, layer 24 | 0.062 | 0.037 |
| InterProt Top-k code, layer 32 | 0.066 | 0.027 |

The released L1 codes and the intermediate pre-Top-k code keep rare latents with small
activations and are distorted by standardization. Keeping only the 64 largest latents of
an L1 code at each residue removes nearly all of it. The released Top-k codes are not
affected in this way: clipping extreme held-out values changes their R2 by 0.003 or less
in each of the seven Top-k SAEs under random splits, and by 0.018 or less with whole
positions held out. These values use random splits of variants within an assay and
measure interpolation within a measured library; results with positions held out are in
`outputs/round3_numbers.txt` and `outputs/round4_numbers.txt`.

The effect also appears in per-residue classification. For three-state secondary
structure on CB513 from layer 24 of ESM-2 650M, z-scoring lowers the accuracy of the
released L1 code by 0.21 when the probe is trained on 10 proteins and by 0.03 with 1,000
proteins, with the penalty selected from the grid of the written plan
(`outputs/study26_numbers.txt`). With a wider grid, chosen after those results had been
seen, the values are 0.29 and 0.005 (`outputs/study26_wide_numbers.txt`).

Three further analyses are in `outputs/round5_ordering.txt` and
`outputs/round5_numbers.txt`. The ordering of the ten released codes changes with the
scaling: an L1 code is the best code of an assay in 1 of 84 assays under z-scoring and in
31 under the selected convention, while choosing a code by its z-scored R2 costs a median
of 0.006. Rare latents whose largest fitting activation is below one tenth of the median
nonzero activation of the code, 17% to 24% of the rare latents, give 91% to 94% of the
recovery from clipping. With 96 rows for fitting and validation the gap of the layer-24
L1 code under z-scoring is 1.18, against 0.39 with all rows; at 48 and 96 rows the
convention selected on validation is less reliable than centring.

The later runs were specified before they were started. `outputs/prereg_round3.md`,
`outputs/prereg_round4.md` and `outputs/prereg_round5.md` hold the predictions and
decision rules with their timestamps, and the three `outputs/prereg_round*_outcomes.md`
files list the outcomes, including the predictions that did not hold and the departures
from the plans. The plans were not registered externally.

## Layout

The repository mirrors the working tree of the analysis, so the scripts run from
`analysis/` without a change of path.

| Directory | Files | Size | Content |
|---|---|---|---|
| `./` | 1 | 0.0 MB | The reference module of the exploratory two-objective analysis. |
| `analysis/` | 99 | 0.7 MB | Extraction, analysis, summary, table and figure scripts, and tests. |
| `analysis/outputs/` | 109 | 7.6 MB | Statistical outputs: wide tables of per-assay results, the summary files from which every reported number is taken, and the outputs of the exploratory analysis. |
| `analysis/outputs/lownsae/` | 6 | 0.2 MB | Per-assay results of the re-run of a published low-N pipeline. |
| `analysis/outputs/ss_store/` | 2 | 0.1 MB | Proteins of the secondary-structure data used by the classification probes, and the three draws. |
| `analysis/outputs/study10/` | 84 | 0.6 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study10_rv/` | 84 | 0.3 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study11/` | 84 | 0.2 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study13/` | 84 | 2.1 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study14/` | 84 | 0.9 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study15/` | 84 | 1.8 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study16/` | 84 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study19/` | 168 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study19_l20/` | 168 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study19_l40/` | 168 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study19_l70/` | 168 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study20/lasso/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_conv/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_interplm_l18/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_interplm_l18_conv/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_interplm_l24/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_interplm_l24_iter20k/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_interplm_l30/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_iter20k/` | 21 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/lasso_iter20k_wide/` | 21 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_interplm_l18/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_interplm_l24/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_interplm_l30/` | 84 | 0.0 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_tuned/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_tuned_interplm_l24/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_wide/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study20/mlp_wide_interplm_l24/` | 84 | 0.1 MB | Per-assay results of one read-out run (model, SAE family and layer in the directory name). |
| `analysis/outputs/study21/` | 84 | 1.6 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study22/` | 84 | 3.7 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study23/` | 84 | 0.8 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study24/` | 168 | 2.3 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study25/` | 84 | 0.4 MB | Per-assay probe results, one file per assay. |
| `analysis/outputs/study26/` | 30 | 15.9 MB | Classification probes, grid of the plan: one file of fits and one of per-protein counts for each draw and training size. |
| `analysis/outputs/study26_wide/` | 30 | 16.0 MB | The same with the grid of C extended to 1e-8. |
| `analysis/outputs/study27/` | 168 | 1.6 MB | Clipping by frequency and magnitude of the latents, released L1 codes: probe results and, in `*__cells.csv`, the latents of each cell. |
| `analysis/outputs/study28/` | 84 | 5.4 MB | Probes with 48 to 384 rows and with all rows. |
| `analysis/outputs_s9_center/` | 15 | 1.3 MB | Statistical outputs of the exploratory two-objective analysis re-run under one scaling convention. |
| `analysis/outputs_s9_floor025/` | 15 | 1.3 MB | Statistical outputs of the exploratory two-objective analysis re-run under one scaling convention. |
| `analysis/outputs_s9_z/` | 15 | 1.3 MB | Statistical outputs of the exploratory two-objective analysis re-run under one scaling convention. |

`MANIFEST.csv` lists every file with its size, SHA-256 checksum and licence.

## Running

```bash
pip install "numpy>=2.4" "pandas>=2.3" "scipy>=1.17" "matplotlib>=3.10" torch safetensors
cd analysis

python summarize_study13.py        # block-60 comparisons -> outputs/study13_numbers.txt
python summarize_study15_16.py     # InterPLM L1 SAEs and controls
python summarize_study19.py        # float32 repeat, four blocks
python summarize_study20.py        # lasso and MLP read-outs
python summarize_round3.py         # runs specified in outputs/prereg_round3.md
python summarize_round4.py         # cut L1 code; clipping with positions held out
python summarize_study26.py study26        # classification probes, grid of the plan
python summarize_study26.py study26_wide   # classification probes, extended grid
python analyze_code_ordering.py    # ordering of the ten released codes
python summarize_round5.py         # magnitude cells; fitting-size curve
python make_tables_r3.py           # tables of the 84-assay analysis -> outputs/tables/
python make_tables_round3.py       # tables of the round-3 runs -> outputs/tables/
python make_tables_round4.py       # tables of the round-4 runs -> outputs/tables/
python make_tables_round5.py       # tables of the round-5 analyses -> outputs/tables/
python make_figures_r3.py          # figures -> outputs/
python make_figure_released.py     # figure of the ten released codes
python make_figure_residue.py      # figure of the classification probes
python test_scaling_primitives.py  # scaling conventions against direct computation
python test_round3.py              # helpers of the round-3 runs, each with a control
python test_round5.py              # helpers of the round-5 runs, each with a control
python synthetic_demo.py           # the effect in a design with no protein model
```

These read the per-assay results under `outputs/` and need no model weights. They rewrite
the summary files in place, and the rewritten files are identical to the released ones.
The exception is `outputs/synthetic_demo.csv`: its z-scored wide code takes large negative
R2 values that reproduce to about seven significant digits, because the Gram matrix is
accumulated in float32 with a rounding that depends on the number of threads.

The main protocol is `study13_main.py` (ridge probes, five random folds, random 15%
validation, penalty grid 1e-4 to 1e9, twelve conventions). `study14_layers.py` repeats it
for blocks 20, 40 and 70, `study15_interplm.py` for the InterPLM SAEs,
`study16_controls.py` holds the clipping and reduction controls, `study19_fp32.py` the
float32 repeat, and `study20_readouts.py` the lasso and MLP read-outs.
`study21_interplm_position.py` holds positions out for the L1 codes and repeats the fold
permutation, `study22_layers_full.py` runs every convention, the clipping tests and
held-out positions at blocks 20, 40 and 70, `study23_nested_k.py` crosses k with the
scaling and selects k inside the folds, and `study24_interprot.py` evaluates the
InterProt Top-k SAEs. `study25_position_clipping.py` repeats the clipping tests with
positions held out for the seven Top-k SAEs, and `study26_residue_probes.py` fits the
per-residue classification probes on the store written by `extract_esm2_ss.py`
(`outputs/ss_store/proteins.csv` and `draws.json` record the proteins of each draw).
`study27_magnitude.py` clips the standardized values of the L1 codes by frequency and
magnitude of the latents, and `study28_size_curve.py` repeats the probes with 48 to 384
rows.
`run_round3_*.sh`, `run_round4_*.sh` and `run_round5_cpu.sh` are the job chains as they were run; they call a
local job queue (`gpuq`) and are kept as a record. These scripts, the
`extract_*.py` scripts and `revision_numbers.py` read representation stores, which are
not in this repository because of their size (about 8 GB). The stores are regenerated by
`scaleup_extract.py`, `extract_layers.py`, `extract_esm2.py`, `extract_fp32_l60.py` and
`extract_fp32_layers.py` from the public model releases named below.

The earlier scripts (`study1` to `study12`, `scaleup_*.py`, `analyze_*.py`,
`run_single_pass_evaluation.py`) hold the exploratory two-objective analysis and the
protocol of the first version of the study, both of which are reported in the ESI.
Several of them set a `ROOT` path at the top that has to be changed to the location of
the data.

## Third-party material

Measurements are from [ProteinGym](https://proteingym.org) and the studies cited there;
only derived quantities are redistributed. The secondary-structure labels are those of
the NetSurfP-2.0 training set and of CB513 as distributed in the Hugging Face dataset
`proteinea/secondary_structure_prediction`; they are not redistributed. Model weights are not redistributed. The
analysis used ESMC-6B with its sparse autoencoders
(`ESMC-6B-sae-k64-codebook16384`, revision `95670cd7`; ESMC-6B revision `45b0fa5d`),
ESM-2 650M, the InterPLM sparse autoencoders (revision `5121c4c7`), and the InterProt
sparse autoencoders (`liambai/InterProt-ESM2-SAEs`, revision `3ded2e51`).

## Licence

Code (`*.py`, `*.sh`) is under the MIT licence (`LICENSE`). Everything
under `analysis/outputs/` is under CC BY 4.0 (`LICENSE-DATA.txt`).
