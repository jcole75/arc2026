#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: Son's "wawa" accuracy check on Jethro: the INT8 W8A8 27B (RukaRat imatrix build) scored teacher-forced on
#   the same 12 recorded long-thinking traces as the 12-Oct drift screen (runs/corpus24s), compared with ctl-a (the
#   official FP8 weights, fp8 KV) and put through the gate written before that screen (gate.py). run_screen.sh waits
#   for download_w8a8.sh's "done" line first. Run from ~/arc2/opus-acc with setsid nohup.
# SRP/DRY check: Pass - sequencing only.
set -u
cd "$(dirname "$0")/.."
# 12-Oct 17:06 UTC: CUTLASS refused INT8 on GB10 ("Int8 not supported on SM121"); the L4 (sm_89) has it.
export DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel
bash code/run_screen.sh runs/corpus24s/traces runs/screen1 w8a8w:w8a8:fp8:TRITON_ATTN:2
if [ -f runs/screen1/w8a8w/done ]; then
  python3 -I code/drift_probe.py compare runs/screen1/ctl-a runs/screen1/w8a8w --json runs/screen1/compare_w8a8w.json \
    >> runs/screen1/screen.log 2>&1
  python3 -I code/gate.py runs/screen1 > runs/screen1/gate.txt 2>&1
fi
echo "$(date -u +%H:%M:%SZ) screen_w8a8 finished" >> runs/screen1/screen.log
