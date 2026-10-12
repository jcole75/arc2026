#!/usr/bin/env bash
set -euo pipefail
C1E_REPORT_ROOT=/home/ubuntu/runs/opsd_c1c_hinted147_20261011
mkdir -p "$C1E_REPORT_ROOT/c1e"
exec 8>"$C1E_REPORT_ROOT/c1e/terminal_report_cpu.lock"
flock -n 8 || exit 0
while [[ ! -f "$C1E_REPORT_ROOT/c1e_terminal.json" ]]; do sleep 5; done
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec /home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python "$C1E_REPORT_ROOT/source_c1e_r1/scripts/opsd/summarize_c1e_20261012.py"
