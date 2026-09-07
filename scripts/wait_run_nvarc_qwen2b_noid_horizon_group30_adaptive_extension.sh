#!/usr/bin/env bash
set -Eeuo pipefail

UPPER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/noid_horizon_group30_upper_extension_v128_db64_r16

while [[ ! -f "${UPPER}/HORIZON_SELECTION_COMPLETE" && ! -f "${UPPER}/HORIZON_EXTENSION_REQUIRED" ]]; do
  [[ ! -f "${UPPER}/FAILED" ]]
  sleep 30
done
if [[ -f "${UPPER}/HORIZON_SELECTION_COMPLETE" ]]; then
  exit 0
fi
exec /home/jcole75/arc2026/scripts/run_local_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.sh
