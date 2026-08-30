#!/usr/bin/env bash
set -euo pipefail

output_root=/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828/quality_medium_identity_holdout15_c8_recovery
mkdir -p "$output_root/scratch"

exec env PYTHONPATH=. python3 -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  --base-url http://127.0.0.1:18000 \
  --model-name qwen38-27b-fp8 \
  --task-ids 221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14 \
  --output "$output_root/result.json" \
  --outer-views identity \
  --parallel-workers 8 \
  --scratch-root "$output_root/scratch" \
  --max-tokens 8192 \
  --timeout-s 900 \
  --wait-s 60 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 0.0 \
  --repetition-penalty 1.0 \
  --reasoning-effort medium \
  --reasoning-budget -1 \
  --thinking-token-budget 4096 \
  --reasoning-control legacy \
  --chat-template-thinking on \
  --tool-profile nemotron_sft \
  --max-tool-rounds 2 \
  --forced-verification-retries 1 \
  --consensus-min-votes 1 \
  --defer-solutions-until-scoring
