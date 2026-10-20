#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: Drift check of the 4-bit weights the Kaggle notebooks actually attach (josephayanda/qwen3-8-27b-gptq-w4a16
#   v2, GPTQ W4A16), which is not the RedHat INT4 the 12-Oct screen tested (0.067, BORDERLINE). Same 12 recorded
#   traces, ctl-a control and gate. The Mac copies the weights in and writes the "done" line run_screen.sh waits for.
#   Run from ~/arc2/opus-acc with setsid nohup.
# SRP/DRY check: Pass - sequencing only.
set -u
cd "$(dirname "$0")/.."
bash code/run_screen.sh runs/corpus24s/traces runs/screen1 w4gptq:w4gptq:fp8:TRITON_ATTN:2
if [ -f runs/screen1/w4gptq/done ]; then
  python3 -I code/drift_probe.py compare runs/screen1/ctl-a runs/screen1/w4gptq --json runs/screen1/compare_w4gptq.json \
    >> runs/screen1/screen.log 2>&1
  python3 -I code/gate.py runs/screen1 > runs/screen1/gate.txt 2>&1
fi
echo "$(date -u +%H:%M:%SZ) screen_w4gptq finished" >> runs/screen1/screen.log
