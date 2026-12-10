#!/bin/bash
# Wider MLP grid (Amendment 4): block 60, then the L1 code at ESM-2 layer 24.
cd "$(dirname "$0")"
LOG=outputs/round3_gpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
gpuq run --mem 8 --ncpu 1 --name mlp-wide-60 -- python study20_readouts.py --model mlp --mlp-grid wide > outputs/study20_mlp_wide.log 2>&1
say "wide mlp block 60 exit $?"
gpuq run --mem 6 --ncpu 1 --name mlp-wide-l24 -- python study20_readouts.py --model mlp --mlp-grid wide --family interplm --layer 24 > outputs/study20_mlp_wide_interplm_l24.log 2>&1
say "wide mlp interplm layer 24 exit $?"
echo done > outputs/round3_gpu2_chain.done
