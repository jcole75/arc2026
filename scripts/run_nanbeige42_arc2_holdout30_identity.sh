#!/usr/bin/env bash
# Frozen Nanbeige4.2-3B protocol selected on ARC 1.5 hard10.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ROOT="${NANBEIGE42_RUN_ROOT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/holdout30_identity_xhigh_160k_unlimited}"
OUTPUT="${NANBEIGE42_OUTPUT:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/holdout30_identity_xhigh_160k_unlimited.json}"
LOG="${NANBEIGE42_RUN_LOG:-/media/jcole75/8T/arc2026-runs/nanbeige42-opencode/holdout30_identity_xhigh_160k_unlimited.run.log}"
BASE_URL="${NANBEIGE42_BASE_URL:-http://127.0.0.1:8091}"
TASK_IDS="16b78196,16de56c4,221dfab4,247ef758,2d0172a1,332f06d7,36a08778,3dc255db,409aa875,446ef5d2,4a21e3da,4c416de3,53fb4810,581f7754,62593bfd,7666fa5d,78332cb0,7b0280bc,7b3084d4,88bcf3b4,8f215267,9385bd28,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc,dd6b8c4b,e12f9a14,f560132c"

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
  --challenges data/arc-agi-2_evaluation_challenges.json \
  --solutions data/arc-agi-2_evaluation_solutions.json \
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
