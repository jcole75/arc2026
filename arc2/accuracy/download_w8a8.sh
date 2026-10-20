#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: Fetch RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP (INT8 weights and per-token INT8 activations on every
#   large linear layer, GDN projections included; 31.2 GB) onto Jethro for the drift screen, Son's "wawa" test of
#   12-Oct. Plain HTTP (xet buffered a download in RAM on 12-Oct), up to five tries, and "done <repo>" in
#   logs/download.log when complete, which run_screen.sh waits for. Run from ~/arc2/opus-acc.
# SRP/DRY check: Pass - download only.
set -u
export PATH=$HOME/.local/bin:$PATH
export HF_XET_HIGH_PERFORMANCE=0
export HF_HUB_DISABLE_XET=1
r=RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP
echo "$(date -u +%FT%TZ) start $r" >> logs/download.log
for i in 1 2 3 4 5; do
  if hf download "$r" --max-workers 8 > logs/dl_$(basename $r).log 2>&1; then
    echo "$(date -u +%FT%TZ) done $r (try $i)" >> logs/download.log
    exit 0
  fi
  echo "$(date -u +%FT%TZ) $r try $i failed: $(tail -c 300 logs/dl_$(basename $r).log | tr '\n' ' ')" >> logs/download.log
  sleep 20
done
echo "$(date -u +%FT%TZ) FAILED $r" >> logs/download.log
