#!/usr/bin/env bash
# Entry for the arc3-jobs box (Kaggle GPU image, 4x L4). Logs go to /kaggle/working/run.log via the box runner.
set -uo pipefail
echo "fnx_int3 start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
df -h / /tmp || true
free -g || true
python3 -u /kaggle/input/job/fnx_int3.py
echo "fnx_int3 exit $? $(date -u +%FT%TZ)"
