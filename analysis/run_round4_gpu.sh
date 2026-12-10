#!/bin/bash
# E10 of outputs/prereg_round4.md: per-residue secondary-structure probes.
# The check (30 proteins) must agree with scikit-learn (objective within 1e-4 relative,
# test accuracy within 0.002) and give an accuracy close to the largest class share with
# permuted training labels (at most 0.03 above it); otherwise the full run is skipped.
cd "$(dirname "$0")"
LOG=outputs/round4_gpu_chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
until [ -f outputs/study26_check.done ]; do sleep 30; done
python - >> $LOG <<'PY'
import re
t = open("outputs/study26_check.log").read()
rel = [abs(float(x)) for x in re.findall(r"relative difference ([+-][\d.e+-]+)\)", t)]
acc = [abs(float(a) - float(b)) for a, b in re.findall(r"test accuracy ([\d.]+) \| ([\d.]+)", t)]
perm = re.search(r"permuted training labels: test accuracy max ([\d.]+), median [\d.]+; share of the largest class ([\d.]+)", t)
ok = len(rel) == 10 and max(rel) <= 1e-4 and max(acc) <= 0.002 and perm and float(perm.group(1)) <= float(perm.group(2)) + 0.03
print("check study26: fits", len(rel), "worst relative objective difference", max(rel) if rel else "n/a",
      "worst accuracy difference", max(acc) if acc else "n/a",
      "permuted max", perm.group(1) if perm else "n/a", "OK" if ok else "FAILED")
open("outputs/study26_check.status", "w").write("OK" if ok else "FAILED")
PY
if [ "$(cat outputs/study26_check.status)" = "OK" ]; then
  say "start study26"
  gpuq run --mem 10 --ncpu 2 --name s26 -- python study26_residue_probes.py > outputs/study26.log 2>&1
  say "end study26 ($(ls outputs/study26 2>/dev/null | wc -l) files)"
else
  say "study26 SKIPPED: check failed"
fi
echo done > outputs/round4_gpu_chain.done
