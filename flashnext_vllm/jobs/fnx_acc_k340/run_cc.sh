#!/usr/bin/env bash
# Entry for the continue-capped box (Kaggle GPU image, 4x L4): resume a run's capped outputs (fnx_cc.py).
set -uo pipefail
echo "fnx_cc start $(date -u +%FT%TZ) host=$(hostname) arm=${FNX_CC_ARM:-int8}"
nvidia-smi -L || true
df -h / /tmp || true
python3 -u /kaggle/input/job/fnx_cc.py
echo "fnx_cc exit $? $(date -u +%FT%TZ)"
