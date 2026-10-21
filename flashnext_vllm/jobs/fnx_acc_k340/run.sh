#!/usr/bin/env bash
# Entry for the arc2-jobs box (Kaggle GPU image, 4x L4). Logs go to /kaggle/working/run.log via the box runner.
set -uo pipefail
echo "fnx_acc_k340 start $(date -u +%FT%TZ) host=$(hostname) arms=${FNX_ACC_ARMS:-int4} panel=${FNX_ACC_PANEL:-targets30}"
nvidia-smi -L || true
df -h / /tmp /dev/shm || true
free -g || true
python3 -u /kaggle/input/job/fnx_acc.py
echo "fnx_acc exit $? $(date -u +%FT%TZ)"
