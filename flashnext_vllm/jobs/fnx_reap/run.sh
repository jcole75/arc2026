#!/bin/bash
# arc2-jobs box job: REAP calibration capture on the unpruned served Flash-Next (ARC-2 training tasks) + offline REAP scores.
set -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /tmp /kaggle/working | tail -2
exec python3 -u /kaggle/input/job/fnx_reap.py
