#!/bin/bash
# B1 and B3 of outputs/prereg_round5.md: magnitude cells for the L1 codes (study27) and the
# fitting-size curve (study28). The pilots (three assays each, run before this script) must
# have reproduced the stored centring arms within 1e-5 and given a held-out R2 of at most
# 0.02 with the outcome permuted; otherwise the full runs are skipped and reported.
# Every job uses 5 cores, as the runs of rounds 3 and 4.
cd "$(dirname "$0")"
LOG=outputs/round5_cpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
python - >> $LOG <<'PY'
import re
ok_all = True
for name in ("study27", "study28"):
    t = open(f"outputs/{name}_check.log").read()
    cen = [float(x) for x in re.findall(r"\] \S+ center: .*?largest \|difference\| ([\d.e+-]+)", t)]
    perm = [float(x) for x in re.findall(r"permuted outcome.*?max R2 = ([+-][\d.]+)", t)]
    need = 3 if name == "study27" else 6
    ok = len(cen) == 3 and len(perm) == need and max(cen) <= 1e-5 and max(perm) <= 0.02
    ok_all &= ok
    print(f"check {name}: centring arm worst {max(cen) if cen else 'n/a'}, permuted max "
          f"{max(perm) if perm else 'n/a'} ({len(cen)} assays)", "OK" if ok else "FAILED")
open("outputs/round5_check.status", "w").write("OK" if ok_all else "FAILED")
PY
if [ "$(cat outputs/round5_check.status)" != "OK" ]; then
  say "round 5 SKIPPED: pilot check failed"
  echo failed > outputs/round5_cpu_chain.done
  exit 1
fi
say "start study27 and study28"
gpuq run --mem 0 --ncpu 5 --name s27 -- python study27_magnitude.py > outputs/study27_w0.log 2>&1 &
P27=$!
gpuq run --mem 0 --ncpu 5 --name s28-w0 -- python study28_size_curve.py > outputs/study28_w0.log 2>&1 &
P28=$!
wait $P27
say "end study27 ($(ls outputs/study27 | grep -vc cells) files)"
gpuq run --mem 0 --ncpu 5 --name s28-w1 -- python study28_size_curve.py --reverse > outputs/study28_w1.log 2>&1
wait $P28
say "end study28 ($(ls outputs/study28 | wc -l) files)"
echo done > outputs/round5_cpu_chain.done
