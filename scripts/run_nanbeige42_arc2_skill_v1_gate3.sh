#!/usr/bin/env bash
# Frozen three-task gate for Nanbeige4.2-3B with ARC-2 executable-induction v1.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="${NANBEIGE42_STAMP:-20260829}"
RUN_ROOT="${NANBEIGE42_RUN_ROOT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/arc2_skill_v1_disjoint_gate3_xhigh_160k_o65k_${STAMP}}"
OUTPUT="${NANBEIGE42_OUTPUT:-${RUN_ROOT}.json}"
LOG="${NANBEIGE42_RUN_LOG:-${RUN_ROOT}.run.log}"
BASE_URL="${NANBEIGE42_BASE_URL:-http://127.0.0.1:8091}"
TASK_IDS="16b78196,16de56c4,247ef758"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1

if ! curl -fsS --max-time 5 "$BASE_URL/health" >/dev/null; then
  echo "Nanbeige llama-server is not healthy at $BASE_URL" >&2
  exit 1
fi

cd "$ROOT"
exec env PYTHONPATH=. python3 -u scripts/eval_opencode_airv_arc2.py \
  --task-ids "$TASK_IDS" \
  --views identity \
  --challenges data/arc-agi-2_evaluation_challenges.json \
  --solutions data/arc-agi-2_evaluation_solutions.json \
  --run-root "$RUN_ROOT" \
  --output "$OUTPUT" \
  --base-url "$BASE_URL" \
  --model-id nanbeige4.2-3b-q8_0 \
  --opencode-variant xhigh \
  --context-size 163840 \
  --output-limit 65536 \
  --stage-timeout 1800 \
  --recovery-timeout 900 \
  --final-candidate-timeout 900 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 8192 \
  --final-candidate-reasoning-budget 4096 \
  --raw-tool-recovery-rounds 4 \
  --view-concurrency 1 \
  --job-timeout 3600 \
  --sandbox-network-mode isolated \
  --opencode-bin /home/jcole75/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --solver-tool-first \
  --arc2-agent-skill \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --resume
