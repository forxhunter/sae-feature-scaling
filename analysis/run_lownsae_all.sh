#!/bin/bash
cd "$(dirname "$0")"
python study18_lownsae.py embed --code-dir outputs/lownsae_code >> outputs/lownsae_embed.log 2>&1
OMP_NUM_THREADS=12 python study18_lownsae.py probe --code-dir outputs/lownsae_code >> outputs/lownsae_probe.log 2>&1
echo DONE > outputs/lownsae/done.flag
