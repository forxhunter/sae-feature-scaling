#!/bin/bash
# Follow-up to run_round3_cpu.sh: repeat of two lasso runs with the convergence record.
# The lasso of block 60 and of ESM-2 layer 18 was run before study20_readouts.py recorded
# whether the selected point of the path had converged. The repeat writes to
# outputs/study20/lasso_conv and outputs/study20/lasso_interplm_l18_conv; its R2 must equal
# the first run.
cd "$(dirname "$0")"
LOG=outputs/round3_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
until [ -f outputs/round3_cpu_chain.done ]; do sleep 120; done
run2() {  # NAME SCRIPT ARGS...: two workers, five cores each
  local name=$1; shift
  say "start $name"
  for w in 0 1; do
    gpuq run --mem 0 --ncpu 5 --name $name-w$w -- python "$@" --worker $w --n-workers 2 > outputs/${name}_w$w.log 2>&1 &
  done
  wait
  say "end $name"
}
run2 study20_lasso_interplm_l18_conv study20_readouts.py --model lasso --family interplm --layer 18 --device cpu --tag _conv
run2 study20_lasso_conv study20_readouts.py --model lasso --device cpu --tag _conv
echo done > outputs/round3_cpu2_chain.done
