#!/usr/bin/env bash
set -euo pipefail

result=/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828/quality_medium_identity_holdout15_32k_c4/result.json
if [[ -s "$result" ]]; then
  echo "Quality run already terminal at $result"
  exit 0
fi

exec /home/jcole75/arc2026/scripts/run_vast_qwen38_fp8_mtp1_medium_holdout15_32k_c4.sh
