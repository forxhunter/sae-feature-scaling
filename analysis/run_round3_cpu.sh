#!/bin/bash
# CPU chain of the round-3 runs. Every stage goes through gpuq (two workers of five cores),
# and a stage whose pilot check fails is skipped and reported, not forced.
cd "$(dirname "$0")"
LOG=outputs/round3_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
PILOT="ERBB2_HUMAN_Elazar_2016 R1AB_SARS2_Flynn_2022 TAT_HV1BR_Fernandes_2016"

run2() {  # run2 NAME SCRIPT ARGS...: two workers, wait for both
  local name=$1; shift
  say "start $name"
  for w in 0 1; do
    gpuq run --mem 0 --ncpu 5 --name $name-w$w -- python "$@" --worker $w --n-workers 2 > outputs/${name}_w$w.log 2>&1 &
  done
  wait
  say "end $name"
}

check_ok() {  # check_ok LOGFILE: reproduction within 1e-5, permuted-outcome R2 at most 0.02
  python - "$1" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
worst = re.search(r"worst difference ([0-9.e+-]+)", t)
perm = [float(x) for x in re.findall(r"max R2 = ([+-][0-9.]+)", t)]
ok = (worst is None or float(worst.group(1)) < 1e-5) and len(perm) >= 3 and max(perm) <= 0.02
print("check", sys.argv[1], "worst", worst.group(1) if worst else "n/a", "permuted max", max(perm) if perm else "n/a", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
}

wait_file() { until [ -e "$1" ]; do sleep 60; done; }

# E1 and E2: the pilots were started by hand; wait for them.
until grep -q "worst difference" outputs/study21_check.log && grep -q "worst difference" outputs/study22_check.log; do sleep 30; done
if check_ok outputs/study21_check.log >> $LOG; then run2 study21 study21_interplm_position.py; else say "study21 SKIPPED"; fi
if check_ok outputs/study22_check.log >> $LOG; then run2 study22 study22_layers_full.py; else say "study22 SKIPPED"; fi

# E4
gpuq run --mem 0 --ncpu 10 --name chk23 -- python study23_nested_k.py --check $PILOT > outputs/study23_check.log 2>&1
if check_ok outputs/study23_check.log >> $LOG; then run2 study23 study23_nested_k.py; else say "study23 SKIPPED"; fi

# E7, layer 24 (activations already stored). The forward-pass test was run by hand.
gpuq run --mem 0 --ncpu 10 --name chk24 -- python study24_interprot.py --layers 24 --check $PILOT > outputs/study24_check.log 2>&1
if [ -e outputs/study24_verify.ok ] && check_ok outputs/study24_check.log >> $LOG; then
  run2 study24_l24 study24_interprot.py --layers 24
else say "study24 layer 24 SKIPPED"; fi

# E3: probes on the float32 stores of blocks 20, 40, 70
wait_file outputs/extract_fp32_layers.done
if grep -q "exit 0" outputs/extract_fp32_layers.done; then
  for L in 20 40 70; do run2 study19_l$L study19_fp32.py --layer $L; done
else say "fp32 extraction failed: $(cat outputs/extract_fp32_layers.done)"; fi

# E7, layers 16 and 32 (after the ESM-2 pass of the GPU chain)
wait_file outputs/extract_esm2_interprot.done
if [ -e outputs/study24_verify.ok ] && grep -q "exit 0" outputs/extract_esm2_interprot.done; then
  run2 study24_l16-32 study24_interprot.py --layers 16 32
else say "study24 layers 16, 32 SKIPPED"; fi

# E5: lasso on the L1 codes
for L in 18 24 30; do run2 study20_lasso_interplm_l$L study20_readouts.py --model lasso --family interplm --layer $L --device cpu; done

# E6b: ranking analysis under three conventions, one process at a time (memory)
for S in z center floor0.25; do
  D=outputs_s9_$(echo $S | tr -d .)
  say "start s9 $S"
  gpuq run --mem 0 --ncpu 10 --name s9-$S -- python run_single_pass_evaluation.py --scaling $S --out-dir $D --plm-dir outputs > outputs/s9_$S.log 2>&1 \
    && gpuq run --mem 0 --ncpu 4 --name s9stat-$S -- python analyze_statistics.py --out-dir $D > outputs/s9_${S}_stats.log 2>&1
  say "end s9 $S exit $?"
done
say "CHAIN DONE"
echo done > outputs/round3_cpu_chain.done
