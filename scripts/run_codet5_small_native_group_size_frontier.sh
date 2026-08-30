#!/usr/bin/env bash
set -euo pipefail

# Full, standalone CodeT5-small group-size frontier on a fixed prefix (or all)
# of ARC-AGI-2 holdout30. No DRM model, support encoder, edit prior, LoRA, or
# architectural modification is used. The full30_frontier arm set contains
# both compute-matched controls and smaller-group over-budget probes.

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_NATIVE_GROUP_STAMP:-$(date +%Y%m%d_%H%M%S)}"
MODEL_PATH="${CODET5_SMALL_MODEL_PATH:-/kaggle/input/codet5_small}"
HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
DATA_PATH="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS_PATH="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json"
IDS_PATH="$HOLDOUT_DIR/holdout_ids.txt"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/codet5_small_native_group_frontier_${STAMP}}"
MASTER_LOG="$RUN_ROOT/run.log"
WAIT_SESSION="${WAIT_SESSION-w1280_projected_g1_auto600_0822}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-30}"
TASK_COUNT="${CODET5_NATIVE_TASK_COUNT:-15}"
ARM_SET="${CODET5_NATIVE_ARM_SET:-frontier}"
AIRV_PER_OUTPUT_LEVELS="${CODET5_NATIVE_AIRV_PER_OUTPUT_LEVELS:-32}"
RUN_FINISHED=0

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$MASTER_LOG") 2>&1

on_exit() {
  local exit_code=$?
  if [[ "$RUN_FINISHED" -ne 1 ]]; then
    printf '%s\n' "exit_code=$exit_code" "ended_at=$(date -Is)" > "$RUN_ROOT/FAILED"
    echo "[$(date -Is)] FAILED native CodeT5 frontier exit_code=$exit_code"
  fi
}
trap on_exit EXIT

require_file() {
  if [[ ! -s "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

wait_for_gpu() {
  while true; do
    local pids=""
    pids="$(gpu_pids)"
    if [[ -n "$WAIT_SESSION" ]] && tmux has-session -t "$WAIT_SESSION" 2>/dev/null; then
      echo "[$(date -Is)] Waiting for tmux session $WAIT_SESSION; GPU PIDs: ${pids:-none}"
    elif [[ -n "$pids" ]]; then
      echo "[$(date -Is)] Waiting for local GPU PIDs: $(echo "$pids" | tr '\n' ' ')"
    else
      return 0
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

require_file "$MODEL_PATH/pytorch_model.bin"
require_file "$MODEL_PATH/config.json"
require_file "$DATA_PATH"
require_file "$SOLUTIONS_PATH"
require_file "$IDS_PATH"

TASK_IDS="$(head -n "$TASK_COUNT" "$IDS_PATH" | paste -sd, -)"
if [[ "$(head -n "$TASK_COUNT" "$IDS_PATH" | awk 'END {print NR}')" -ne "$TASK_COUNT" ]]; then
  echo "Expected at least $TASK_COUNT fixed holdout IDs in $IDS_PATH" >&2
  exit 1
fi

MODEL_SHA256="$(sha256sum "$MODEL_PATH/pytorch_model.bin" | awk '{print $1}')"
echo "[$(date -Is)] Native CodeT5-small group-size frontier queued"
echo "model=$MODEL_PATH"
echo "model_sha256=$MODEL_SHA256"
echo "architecture=T5ForConditionalGeneration full fine-tuning"
echo "context_cap=4096 attention=eager length_sorting=true"
echo "training_batch=3 gradient_accumulation=16 learning_rate=5e-5 warmup_ratio=0.1"
echo "tasks=$TASK_IDS"
echo "run_root=$RUN_ROOT"
rm -f "$RUN_ROOT/FAILED" "$RUN_ROOT/COMPLETE"

run_arm() {
  local group_size="$1"
  local ttt_per_group="$2"
  local phase="$3"
  local airv_per_output="$4"
  if (( TASK_COUNT % group_size != 0 )); then
    echo "group_size=$group_size must divide task_count=$TASK_COUNT" >&2
    return 2
  fi
  local group_count=$(( TASK_COUNT / group_size ))
  local total_ttt=$(( group_count * ttt_per_group ))
  local arm="g${group_size}_ttt${ttt_per_group}_total${total_ttt}_airv${airv_per_output}peroutput_${phase}"
  local arm_dir="$RUN_ROOT/$arm"
  local report_prefix="codet5_small_native_holdout${TASK_COUNT}_${arm}_${STAMP}"

  mkdir -p "$arm_dir"
  echo "[$(date -Is)] START $arm groups=$group_count AIRV=$airv_per_output/test-output"
  env \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 \
    PYTHONPATH="$ROOT_DIR" \
    MODEL_CONFIG_MODULES=codet5_small \
    CODET5_SMALL_MODEL_PATH="$MODEL_PATH" \
    CODET5_MAX_INPUT_LENGTH=4096 \
    CODET5_GROUP_BY_LENGTH=true \
    CODET5_GROUP_ITEMIZED_TEST_ITEMS=true \
    CODET5_INFERENCE_ITEMS_PER_TEST_ITEM="$airv_per_output" \
    CODET5_REUSE_FINETUNED_BETWEEN_GROUPS=false \
    CODET5_SELF_TTT_ENABLED=false \
    ARC_CODET5_TRM_ENABLED=false \
    CODET5_LBR_ENABLED=false \
    CODET5_DIFFERENCE_MAP_ENABLED=false \
    CODET5_GRID_FEATURES_ENABLED=false \
    CODET5_GRID_FEATURE_RERANK_ENABLED=false \
    SIDECARRANK_AIRV_ENABLED=false \
    DATA_PATH="$DATA_PATH" \
    ARC_DATA_PATH="$DATA_PATH" \
    SOLUTIONS_PATH="$SOLUTIONS_PATH" \
    TEST_MODE=1 \
    DETECT_TEST_MODE_ID=false \
    ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_TASK_IDS="$TASK_IDS" \
    TEST_MODE_NUM_TASKS="$TASK_COUNT" \
    TEST_MODE_TTT_ITEMS="$ttt_per_group" \
    TEST_MODE_INFERENCE_ITEMS=1 \
    TEST_MODE_SAMPLE_SEED=42 \
    CODET5_TRAINING_SEED=42 \
    GROUP_SIZE="$group_size" \
    SE="$group_count" \
    PRESERVE_FINETUNED_MODEL=false \
    RELOAD_PATH="$arm_dir/model_fine_tuned" \
    TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 \
    ARC_DISABLE_TQDM=1 \
    ARC_SKIP_GIT_CHANGES_ARCHIVE=1 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    "$PYTHON_BIN" -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "Native CodeT5-small holdout${TASK_COUNT} group frontier: $arm" \
      --run-title "codet5_small_native_$arm"
  touch "$arm_dir/COMPLETE"
  echo "[$(date -Is)] COMPLETE $arm"
}

wait_for_gpu

IFS=',' read -r -a airv_levels <<< "$AIRV_PER_OUTPUT_LEVELS"
for airv_per_output in "${airv_levels[@]}"; do
  if [[ "$ARM_SET" == "frontier" ]]; then
    # Compare every divisor at 6,000 generated TTT examples total, then 9,000.
    run_arm 1 400 compute_matched_6000 "$airv_per_output"
    run_arm 3 1200 compute_matched_6000 "$airv_per_output"
    run_arm 5 2000 compute_matched_6000 "$airv_per_output"
    run_arm 15 6000 compute_matched_6000 "$airv_per_output"
    run_arm 1 600 extra_exposure_9000 "$airv_per_output"
    run_arm 3 1800 extra_exposure_9000 "$airv_per_output"
    run_arm 5 3000 extra_exposure_9000 "$airv_per_output"
    run_arm 15 9000 extra_exposure_9000 "$airv_per_output"
  elif [[ "$ARM_SET" == "airv_core" ]]; then
    # High-information rerun after the low-AIRV pilot: strongest dense arms,
    # plus one smaller-group and one matched-exposure control.
    run_arm 5 3000 airv_budget_rerun "$airv_per_output"
    run_arm 15 9000 airv_budget_rerun "$airv_per_output"
    run_arm 3 1800 airv_budget_rerun "$airv_per_output"
    run_arm 5 2000 airv_budget_rerun "$airv_per_output"
  elif [[ "$ARM_SET" == "full30_frontier" ]]; then
    if [[ "$TASK_COUNT" -ne 30 ]]; then
      echo "full30_frontier requires CODET5_NATIVE_TASK_COUNT=30" >&2
      exit 2
    fi
    # The historical full-suite CodeT5 reference used 20,000 TTT examples.
    # First establish that matched frontier at multiple group sizes.
    run_arm 30 20000 matched_20000 "$airv_per_output"
    run_arm 15 10000 matched_20000 "$airv_per_output"
    run_arm 5 3333 matched_20000 "$airv_per_output"
    # Then test the DRM finding that smaller groups can benefit from more than
    # their compute-matched share. These are 1.5x exposure for g5/g3 and the
    # DRM-like 1.2x point for taskwise g1.
    run_arm 5 5000 overbudget_30000 "$airv_per_output"
    run_arm 3 2000 matched_20000 "$airv_per_output"
    run_arm 3 3000 overbudget_30000 "$airv_per_output"
    run_arm 1 667 matched_20000 "$airv_per_output"
    run_arm 1 800 overbudget_24000 "$airv_per_output"
  elif [[ "$ARM_SET" == "single" ]]; then
    single_group_size="${CODET5_NATIVE_SINGLE_GROUP_SIZE:?Set CODET5_NATIVE_SINGLE_GROUP_SIZE for single-arm runs}"
    single_ttt_per_group="${CODET5_NATIVE_SINGLE_TTT_PER_GROUP:?Set CODET5_NATIVE_SINGLE_TTT_PER_GROUP for single-arm runs}"
    single_phase="${CODET5_NATIVE_SINGLE_PHASE:-single}"
    run_arm "$single_group_size" "$single_ttt_per_group" "$single_phase" "$airv_per_output"
  else
    echo "Unknown CODET5_NATIVE_ARM_SET=$ARM_SET" >&2
    exit 2
  fi
done

touch "$RUN_ROOT/COMPLETE"
RUN_FINISHED=1
echo "[$(date -Is)] Native CodeT5-small group-size frontier complete"
