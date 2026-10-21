#!/bin/bash
# arc2-jobs box job: Son's INT4 Flash-Next stack (keep-384 jack mask, DP2xTP2+EP4, INT4 KV + BF16 indexer) on eval120 at 64k.
set -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /tmp /kaggle/working | tail -2
exec python3 -u /kaggle/input/job/fnx_acc.py
