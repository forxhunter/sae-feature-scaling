#!/bin/bash
# E9 of outputs/prereg_round4.md: clipping with positions held out for the seven Top-k SAEs.
# The pilot (three assays) must reproduce the stored z arm of the Top-k code within 1e-5 and
# give a held-out R2 of at most 0.02 with the outcome permuted; otherwise the full run is
# skipped and reported.
# Every job uses 5 cores, the thread count of the stored runs of studies 22 and 24: the first
# pilot, with 4 cores, missed the 1e-5 criterion on one arm (1.7e-5, ERBB2, block 60), and a
# repeat of that assay with 5 cores reproduced all 14 arms to 1e-16. The difference is the
# order of floating-point summation, not the script.
cd "$(dirname "$0")"
LOG=outputs/round4_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
PILOT="ERBB2_HUMAN_Elazar_2016 R1AB_SARS2_Flynn_2022 TAT_HV1BR_Fernandes_2016"
say "start study25 pilot"
gpuq run --mem 0 --ncpu 5 --name s25_check -- python study25_position_clipping.py --check $PILOT > outputs/study25_check.log 2>&1
python - >> $LOG <<'PY'
import re, sys
t = open("outputs/study25_check.log").read()
top = [float(x) for x in re.findall(r"topk: z arm.*?largest \|difference\| ([\d.e+-]+)", t)]
perm = [float(x) for x in re.findall(r"permuted outcome, clipped arms: max R2 = ([+-][\d.]+)", t)]
ok = len(top) == 3 and len(perm) == 3 and max(top) <= 1e-5 and max(perm) <= 0.02
print("check study25: Top-k z arm worst", max(top) if top else "n/a", "permuted max", max(perm) if perm else "n/a", "OK" if ok else "FAILED")
open("outputs/study25_check.status", "w").write("OK" if ok else "FAILED")
PY
if [ "$(cat outputs/study25_check.status)" = "OK" ]; then
  say "start study25"
  for w in 0 1; do
    gpuq run --mem 0 --ncpu 5 --name s25-w$w -- python study25_position_clipping.py --worker $w --n-workers 2 > outputs/study25_w$w.log 2>&1 &
  done
  wait
  say "end study25 ($(ls outputs/study25 | wc -l) files)"
else
  say "study25 SKIPPED: pilot check failed"
fi
echo done > outputs/round4_cpu_chain.done
