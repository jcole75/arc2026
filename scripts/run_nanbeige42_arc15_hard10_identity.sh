#!/usr/bin/env bash
# Tune Nanbeige4.2-3B on all ARC 1.5 hard10 tasks before selecting AIRV settings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ROOT="${NANBEIGE42_RUN_ROOT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/hard10_identity_xhigh_160k_unlimited}"
OUTPUT="${NANBEIGE42_OUTPUT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/hard10_identity_xhigh_160k_unlimited.json}"
LOG="${NANBEIGE42_RUN_LOG:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/hard10_identity_xhigh_160k_unlimited.run.log}"
BASE_URL="${NANBEIGE42_BASE_URL:-http://127.0.0.1:8091}"
TASK_IDS="task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1

if ! curl -fsS "$BASE_URL/health" >/dev/null; then
  echo "Nanbeige llama-server is not healthy at $BASE_URL" >&2
  exit 1
fi

cd "$ROOT"
exec env PYTHONPATH=. python3 -u scripts/eval_opencode_airv_arc2.py \
  --task-ids "$TASK_IDS" \
  --views identity \
  --challenges data/arc-agi-1-5_eval_set_100_hard_challenges.json \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json \
  --run-root "$RUN_ROOT" \
  --output "$OUTPUT" \
  --base-url "$BASE_URL" \
  --model-id nanbeige4.2-3b-q8_0 \
  --opencode-variant xhigh \
  --context-size 163840 \
  --output-limit 16384 \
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
  --stop-on-training-pass \
  --resume
