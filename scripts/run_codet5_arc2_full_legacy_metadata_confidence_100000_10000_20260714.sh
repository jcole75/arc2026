#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
cd "$ROOT_DIR"

QUEUE_STAMP="${QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
START_MODEL="${START_MODEL:-/kaggle/input/codet5_small}"
ARC2_DATA="${ARC2_DATA:-$ROOT_DIR/data/arc-agi-2_evaluation_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$ROOT_DIR/data/arc-agi-2_evaluation_solutions.json}"
HOLD_FILE="${HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_arc2_full_metadata_confidence_100k_10k:${QUEUE_STAMP}:$$"
REPORT_PREFIX="codet5_arc2_full_legacy_metadata_confidence_100000_10000_${QUEUE_STAMP}"
RELOAD_PATH="./model_fine_tuned_arc2_full_metadata_confidence_${QUEUE_STAMP}"
RUN_LOG="${RUN_LOG:-run_logs/${REPORT_PREFIX}.log}"
SWEEP_OUTPUT="test_reports/${REPORT_PREFIX}_sweep.json"
HOLD_ACQUIRED=false

mkdir -p "$(dirname "$RUN_LOG")" "$(dirname "$HOLD_FILE")"
exec > >(tee -a "$RUN_LOG") 2>&1

require_file() {
  if [[ ! -s "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

cleanup() {
  if [[ "$HOLD_ACQUIRED" == true ]] && [[ -f "$HOLD_FILE" ]] && grep -Fqx "$HOLD_TOKEN" "$HOLD_FILE"; then
    rm -f "$HOLD_FILE"
    printf '[%s] Removed GPU hold file: %s\n' "$(date -Is)" "$HOLD_FILE"
  fi
}
trap cleanup EXIT INT TERM

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

acquire_gpu_hold() {
  while true; do
    local pids
    pids="$(gpu_pids)"
    if [[ -n "$pids" ]]; then
      printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$pids" | tr '\n' ' ')"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if [[ -e "$HOLD_FILE" ]]; then
      printf '[%s] GPU is free but hold exists; waiting: %s\n' "$(date -Is)" "$HOLD_FILE"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if (set -o noclobber; printf '%s\n' "$HOLD_TOKEN" > "$HOLD_FILE") 2>/dev/null; then
      HOLD_ACQUIRED=true
      if [[ -z "$(gpu_pids)" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

require_file "$START_MODEL/pytorch_model.bin"
require_file "$START_MODEL/config.json"
require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"

read -r CHALLENGE_COUNT TEST_OUTPUT_COUNT < <(.venv/bin/python - "$ARC2_DATA" <<'PY'
import json
import sys

challenges = json.load(open(sys.argv[1]))
print(len(challenges), sum(len(task.get("test", [])) for task in challenges.values()))
PY
)
if [[ "$CHALLENGE_COUNT" -ne 120 ]] || [[ "$TEST_OUTPUT_COUNT" -ne 172 ]]; then
  echo "Expected full ARC2 eval with 120 challenges/172 outputs; found $CHALLENGE_COUNT/$TEST_OUTPUT_COUNT" >&2
  exit 1
fi

RESOLVED_DATASET="$(env ARC_DATA_PATH="$ARC2_DATA" DATA_PATH="$ARC2_DATA" .venv/bin/python -c 'from src.modules.config.paths import get_data_path; print(get_data_path())')"
if [[ "$(realpath "$RESOLVED_DATASET")" != "$(realpath "$ARC2_DATA")" ]]; then
  echo "Dataset resolution mismatch: requested=$ARC2_DATA resolved=$RESOLVED_DATASET" >&2
  exit 1
fi

printf '[%s] Queued CodeT5-small full ARC-AGI-2 eval metadata-confidence capture.\n' "$(date -Is)"
printf '[%s] Base model=%s TTT=100000 AIRV=10000 LBR=off confidence=capture-only.\n' "$(date -Is)" "$START_MODEL"
printf '[%s] Dataset=%s challenges=%s test_outputs=%s.\n' \
  "$(date -Is)" "$ARC2_DATA" "$CHALLENGE_COUNT" "$TEST_OUTPUT_COUNT"
printf '[%s] Prespecified post-hoc comparison: votes versus palette_w4.\n' "$(date -Is)"

RUN_STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
acquire_gpu_hold

env \
  PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH="$ROOT_DIR" \
  ARC_SKIP_GIT_CHANGES_ARCHIVE=1 \
  MODEL_CONFIG_MODULES=codet5_small \
  DATA_PATH="$ARC2_DATA" \
  ARC_DATA_PATH="$ARC2_DATA" \
  SOLUTIONS_PATH="$ARC2_SOLUTIONS" \
  TEST_MODE=1 \
  DETECT_TEST_MODE_ID=false \
  ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
  TEST_MODE_SAMPLE_SEED=42 \
  TEST_MODE_TASK_IDS= \
  TEST_MODE_NUM_TASKS=120 \
  TOTAL_TIME_MINUTES=1440 \
  BUFFER_TIME_MINUTES=10 \
  SE=1 \
  GROUP_SIZE=200 \
  GLOBAL_TTT_ENABLED=true \
  TEST_MODE_TTT_ITEMS=100000 \
  TEST_MODE_INFERENCE_ITEMS=10000 \
  CODET5_SMALL_MODEL_PATH="$START_MODEL" \
  PRESERVE_FINETUNED_MODEL=true \
  RELOAD_PATH="$RELOAD_PATH" \
  CODET5_SELF_TTT_ENABLED=false \
  CODET5_EVAL_BATCH_SIZE=16 \
  CODET5_PREVIEW_INTERVAL_BATCHES=0 \
  CODET5_LBR_ENABLED=0 \
  CODET5_GENERATION_MODE=standard \
  CODET5_LBR_STRICT_CACHE=0 \
  CODET5_LEGACY_METADATA_ENABLED=true \
  CODET5_LEGACY_METADATA_CAPTURE_TOKEN_CONFIDENCE=true \
  CODET5_LEGACY_METADATA_RERANK_ENABLED=false \
  CODET5_LEGACY_METADATA_HARD_FILTER=false \
  CODET5_GRID_FEATURES_ENABLED=false \
  CODET5_GRID_FEATURE_RERANK_ENABLED=false \
  CODET5_DIFFERENCE_MAP_ENABLED=false \
  CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
  CODET5_SYMBOLIC_FILTERS_ENABLED=false \
  SIDECARRANK_AIRV_ENABLED=false \
  .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
    --report-prefix "$REPORT_PREFIX" \
    --title "CodeT5 small full ARC-AGI-2 eval metadata confidence capture from base CodeT5-small 100k TTT 10k AIRV" \
    --run-title codet5_small_arc2_full_metadata_confidence_capture_100k_10k

RUN_REPORT_PATH="$(find run_logs -maxdepth 1 -type f -name 'run_*.json' -newermt "$RUN_STARTED_AT" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
if [[ -z "$RUN_REPORT_PATH" ]]; then
  echo "Evaluation completed but no detailed run JSON was created after $RUN_STARTED_AT" >&2
  exit 1
fi

.venv/bin/python scripts/analyze_codet5_legacy_metadata.py \
  --report "$RUN_REPORT_PATH" \
  --solutions "$ARC2_SOLUTIONS" \
  --output "$SWEEP_OUTPUT" \
  --top 40

.venv/bin/python - "$SWEEP_OUTPUT" <<'PY'
import json
import sys

results = {row["name"]: row for row in json.load(open(sys.argv[1]))["results"]}
for name in ("votes", "palette_w4"):
    row = results[name]
    print(
        f"PRESPECIFIED {name}: top1={row['top1']:.6f} "
        f"top2={row['top2']:.6f} topmax={row['topmax']:.6f} "
        f"retention={row['correct_retention']:.6f}"
    )
PY

printf '[%s] Full ARC2 run and post-hoc sweep completed. Report=%s Sweep=%s\n' \
  "$(date -Is)" "$RUN_REPORT_PATH" "$SWEEP_OUTPUT"
