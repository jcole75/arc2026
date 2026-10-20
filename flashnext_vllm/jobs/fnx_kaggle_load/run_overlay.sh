#!/usr/bin/env bash
# Entry for the arc3-jobs box (Kaggle GPU image, 4x L4): build + verify the fnx_overlay checkpoint.
set -uo pipefail
echo "box_overlay start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
df -h / /tmp || true
free -g || true
python3 -u /kaggle/input/job/box_overlay.py
echo "box_overlay exit $? $(date -u +%FT%TZ)"
