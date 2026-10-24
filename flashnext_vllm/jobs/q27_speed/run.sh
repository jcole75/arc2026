#!/usr/bin/env bash
# Entry for the arc2-jobs box (Kaggle GPU image, 4x L4): Qwen3.8-27B serving speed arms.
set -uo pipefail
echo "q27_speed start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
python3 -u /kaggle/input/job/q27_speed.py
echo "q27_speed exit $? $(date -u +%FT%TZ)"
