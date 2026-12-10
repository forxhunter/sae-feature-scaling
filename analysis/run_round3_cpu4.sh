#!/bin/bash
# Sensitivity of the block-60 lasso read-out, on a systematic subset of the assays (every
# fourth assay in sorted order, outputs/lasso_sensitivity_assays.txt, fixed before the run):
#   _iter20k        iteration limit 20,000, same path (20 penalties down to 1e-3 of the largest)
#   _iter20k_wide   iteration limit 20,000, path extended by one decade at the same spacing
#                   (26 penalties down to 1e-4 of the largest)
# Started after the repeat with the convergence record showed that, under centring, the
# selected penalty was the smallest of the path in a quarter to a third of the folds.
cd "$(dirname "$0")"
LOG=outputs/round3_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
until [ -f outputs/round3_cpu2_chain.done ]; do sleep 60; done
A=$(tr '\n' ' ' < outputs/lasso_sensitivity_assays.txt)
say "start block-60 lasso sensitivity"
for w in 0 1; do
  gpuq run --mem 0 --ncpu 2 --name lasso60_20k-w$w -- python study20_readouts.py --model lasso --device cpu --tag _iter20k --lasso-iter 20000 --assays $A --worker $w --n-workers 2 > outputs/study20_lasso_iter20k_w$w.log 2>&1 &
  gpuq run --mem 0 --ncpu 2 --name lasso60_wide-w$w -- python study20_readouts.py --model lasso --device cpu --tag _iter20k_wide --lasso-iter 20000 --lasso-eps 1e-4 --lasso-n 26 --assays $A --worker $w --n-workers 2 > outputs/study20_lasso_iter20k_wide_w$w.log 2>&1 &
done
# two more workers for the layer-24 run, from the other end of its list
for w in 0 1; do
  gpuq run --mem 0 --ncpu 1 --name l24_20k_rev-w$w -- python study20_readouts.py --model lasso --family interplm --layer 24 --device cpu --tag _iter20k --lasso-iter 20000 --worker $w --n-workers 2 --reverse > outputs/study20_lasso_interplm_l24_iter20k_rev_w$w.log 2>&1 &
done
wait
say "end block-60 lasso sensitivity"
echo done > outputs/round3_cpu4_chain.done
