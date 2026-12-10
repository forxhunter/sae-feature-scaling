#!/bin/bash
# Second half of study25 (worker 1 of 2), run after worker 0 so that the two do not hold 10 of
# the 12 queue cores of the shared machine at once. Same command as in run_round4_cpu.sh.
cd "$(dirname "$0")"
LOG=outputs/round4_cpu_chain.log
until [ -f outputs/round4_cpu_chain.done ]; do sleep 30; done
echo "$(date -u +%FT%TZ) start study25 worker 1" >> $LOG
gpuq run --mem 0 --ncpu 5 --name s25-w1 -- python study25_position_clipping.py --worker 1 --n-workers 2 > outputs/study25_w1.log 2>&1
echo "$(date -u +%FT%TZ) end study25 worker 1 ($(ls outputs/study25 | wc -l) files)" >> $LOG
echo done > outputs/round4_cpu_w1.done
