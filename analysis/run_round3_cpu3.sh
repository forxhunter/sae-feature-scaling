#!/bin/bash
# Sensitivity of the lasso read-out to the iteration limit of the path (ESM-2 layer 24, where
# the selected point reached the limit of 2,000 in the largest share of folds): the same run
# with a limit of 20,000. Output: outputs/study20/lasso_interplm_l24_iter20k.
cd "$(dirname "$0")"
LOG=outputs/round3_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
name=study20_lasso_interplm_l24_iter20k
say "start $name"
for w in 0 1; do
  gpuq run --mem 0 --ncpu 1 --name $name-w$w -- python study20_readouts.py --model lasso --family interplm --layer 24 --device cpu --tag _iter20k --lasso-iter 20000 --worker $w --n-workers 2 > outputs/${name}_w$w.log 2>&1 &
done
wait
say "end $name"
echo done > outputs/round3_cpu3_chain.done
