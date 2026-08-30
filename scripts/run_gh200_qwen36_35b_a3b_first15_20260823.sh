#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/ubuntu/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
RUN_ROOT="${RUN_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8}"
CHALLENGES="${CHALLENGES:-$ROOT_DIR/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json}"
SOLUTIONS="${SOLUTIONS:-$ROOT_DIR/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json}"
MODEL_NAME="${MODEL_NAME:-qwen36-35b-a3b-arc}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"

FIRST3="16b78196,16de56c4,221dfab4"
FIRST5="${FIRST3},247ef758,2d0172a1"
FIRST15="${FIRST5},332f06d7,36a08778,3dc255db,409aa875,446ef5d2,4a21e3da,4c416de3,53fb4810,581f7754,62593bfd"

mkdir -p "$RUN_ROOT"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

run_stage() {
  local stage="$1" task_ids="$2" views="$3" workers="$4"
  views="${OUTER_VIEWS:-$views}"
  local output="$RUN_ROOT/${stage}_${STAMP}.json"
  local tool_args=(
    --tool-profile "${TOOL_PROFILE:-stateful_python}"
    --max-tool-rounds "${MAX_TOOL_ROUNDS:-8}"
    --forced-verification-retries "${FORCED_VERIFICATION_RETRIES:-0}"
  )
  if [[ "${NO_TOOLS:-0}" =~ ^(1|true|yes|on)$ ]]; then
    tool_args=(--no-tools)
  fi
  if [[ -e "$output" || -e "${output%.json}.checkpoint.json" ]]; then
    echo "Refusing to overwrite an existing result: $output" >&2
    return 2
  fi
  "$PYTHON_BIN" -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
    --base-url "$BASE_URL" \
    --model-name "$MODEL_NAME" \
    --challenges "$CHALLENGES" \
    --solutions "$SOLUTIONS" \
    --task-ids "$task_ids" \
    --output "$output" \
    --outer-views "$views" \
    --parallel-workers "$workers" \
    --scratch-root "/home/ubuntu/tool-scratch/$stage-$STAMP" \
    --root-path "$ROOT_DIR" \
    --max-tokens "${MAX_TOKENS:-32768}" \
    --timeout-s "${TIMEOUT_S:-1800}" \
    --wait-s "${WAIT_S:-900}" \
    --temperature "${TEMPERATURE:-1.0}" \
    --top-p "${TOP_P:-0.95}" \
    --top-k "${TOP_K:-20}" \
    --min-p "${MIN_P:-0.0}" \
    --presence-penalty "${PRESENCE_PENALTY:-1.5}" \
    --repetition-penalty "${REPETITION_PENALTY:-1.0}" \
    --request-seed "${REQUEST_SEED:-20260823}" \
    --reasoning-control none \
    --chat-template-thinking "${CHAT_TEMPLATE_THINKING:-on}" \
    --force-nonempty-content \
    "${tool_args[@]}" \
    2>&1 | tee "$RUN_ROOT/${stage}_${STAMP}.log"
}

case "${STAGE:-smoke3}" in
  smoke3) run_stage smoke3 "$FIRST3" identity "${SMOKE_WORKERS:-3}" ;;
  first5) run_stage first5 "$FIRST5" identity,rot90,rot180 "${WORKERS:-8}" ;;
  first15) run_stage first15 "$FIRST15" identity,rot90,rot180 "${WORKERS:-8}" ;;
  *) echo "Unknown STAGE=${STAGE}; choose smoke3, first5, or first15" >&2; exit 2 ;;
esac
