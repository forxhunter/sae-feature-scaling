#!/bin/bash
# GPU chain of the round-3 runs, after the float32 extraction of blocks 20, 40, 70.
cd "$(dirname "$0")"
LOG=outputs/round3_gpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
until [ -e outputs/extract_fp32_layers.done ]; do sleep 60; done
say "fp32 extraction: $(cat outputs/extract_fp32_layers.done)"
gpuq run --mem 5 --ncpu 2 --name esm2-interprot -- python extract_esm2.py --layers 16 32 --dst esm2_stores_interprot > outputs/extract_esm2_interprot.log 2>&1
echo "exit $?" > outputs/extract_esm2_interprot.done
say "esm2 layers 16, 32: $(cat outputs/extract_esm2_interprot.done)"
for L in 18 24 30; do
  gpuq run --mem 6 --ncpu 2 --name mlp-l1-$L -- python study20_readouts.py --model mlp --family interplm --layer $L > outputs/study20_mlp_interplm_l$L.log 2>&1
  say "mlp interplm layer $L exit $?"
done
gpuq run --mem 8 --ncpu 2 --name mlp-tuned-60 -- python study20_readouts.py --model mlp --mlp-grid tuned > outputs/study20_mlp_tuned.log 2>&1
say "tuned mlp block 60 exit $?"
gpuq run --mem 6 --ncpu 2 --name mlp-tuned-l24 -- python study20_readouts.py --model mlp --mlp-grid tuned --family interplm --layer 24 > outputs/study20_mlp_tuned_interplm_l24.log 2>&1
say "tuned mlp interplm layer 24 exit $?"
say "CHAIN DONE"
echo done > outputs/round3_gpu_chain.done
