#!/bin/bash
set -euo pipefail
C1F_RUN_ROOT=/home/ubuntu/runs/opsd_c1c_hinted147_20261011
until [ -f "$C1F_RUN_ROOT/c1f_terminal.json" ]; do sleep 5; done
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
exec /home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python \
  "$C1F_RUN_ROOT/source_c1f_r1/scripts/opsd/summarize_c1f_20261012.py"
