#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

QUEUE_STAMP="20260711_175522"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
START_MODEL="/kaggle/input/codet5_small"
GLOBAL_HOLD_FILE="${GLOBAL_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_hard11_diffmap_ablation_50k_5k:${QUEUE_STAMP}:$$"
PAIR_LOG="run_logs/codet5_hard11_diffmap_ablation_50000_5000_${QUEUE_STAMP}.log"
HOLD_ACQUIRED=false

mkdir -p run_logs
exec > >(tee -a "$PAIR_LOG") 2>&1

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

cleanup() {
  if [[ "$HOLD_ACQUIRED" == true ]] && [[ -f "$GLOBAL_HOLD_FILE" ]] && grep -Fq "$HOLD_TOKEN" "$GLOBAL_HOLD_FILE"; then
    rm -f "$GLOBAL_HOLD_FILE"
    printf '[%s] Removed GPU hold file: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
  fi
}
trap cleanup EXIT

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

acquire_gpu_hold() {
  mkdir -p "$(dirname "$GLOBAL_HOLD_FILE")"
  while true; do
    local pids
    pids="$(gpu_pids)"
    if [[ -n "$pids" ]]; then
      printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$pids" | tr '\n' ' ')"
      ps -fp $pids || true
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if [[ -e "$GLOBAL_HOLD_FILE" ]]; then
      printf '[%s] GPU is free but hold exists; waiting: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if (set -o noclobber; printf '%s\n' "$HOLD_TOKEN" > "$GLOBAL_HOLD_FILE") 2>/dev/null; then
      HOLD_ACQUIRED=true
      pids="$(gpu_pids)"
      if [[ -z "$pids" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

run_case() {
  local case_name="$1"
  local difference_enabled="$2"
  local report_prefix="codet5_hard11_${case_name}_basecodet5_50000_5000_${QUEUE_STAMP}"
  local reload_path="./model_fine_tuned_hard11_${case_name}_basecodet5_${QUEUE_STAMP}"

  printf '[%s] Starting %s. Difference map enabled=%s\n' "$(date -Is)" "$case_name" "$difference_enabled"
  env \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 \
    MODEL_CONFIG_MODULES=codet5_small \
    DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json \
    SOLUTIONS_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json \
    TEST_MODE=1 \
    ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED=42 \
    TEST_MODE_TASK_IDS=task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49 \
    TEST_MODE_NUM_TASKS=11 \
    TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 \
    SE=1 \
    GROUP_SIZE=11 \
    GLOBAL_TTT_ENABLED=true \
    TEST_MODE_TTT_ITEMS=50000 \
    TEST_MODE_INFERENCE_ITEMS=5000 \
    CODET5_SMALL_MODEL_PATH="$START_MODEL" \
    CODET5_TRAINING_SEED=42 \
    PRESERVE_FINETUNED_MODEL=true \
    RELOAD_PATH="$reload_path" \
    CODET5_SELF_TTT_ENABLED=false \
    CODET5_EVAL_BATCH_SIZE=16 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    CODET5_LBR_ENABLED=0 \
    CODET5_GENERATION_MODE=standard \
    CODET5_DIFFERENCE_MAP_ENABLED="$difference_enabled" \
    CODET5_DIFFERENCE_MAP_LOSS_WEIGHT=0.2 \
    CODET5_DIFFERENCE_MAP_POSITIVE_WEIGHT=2.0 \
    CODET5_DIFFERENCE_MAP_HEAD_DIM=128 \
    CODET5_DIFFERENCE_MAP_DROPOUT=0.0 \
    .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "CodeT5 small hard11 ${case_name} from base CodeT5-small 50k TTT 5k AIRV" \
      --run-title "codet5_small_hard11_${case_name}_basecodet5_50k_5k"

  printf '[%s] Completed %s. Report prefix: %s\n' "$(date -Is)" "$case_name" "$report_prefix"
}

require_file "$START_MODEL/pytorch_model.bin"
require_file "$START_MODEL/config.json"
require_file "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
require_file "data/arc-agi-1-5_eval_set_100_hard_solutions.json"

printf '[%s] Queued matched hard11 ablation: 50k TTT / 5k AIRV, baseline then difference map.\n' "$(date -Is)"
printf '[%s] Both runs use base CodeT5-small and training/sample seed 42.\n' "$(date -Is)"

acquire_gpu_hold
run_case baseline false
run_case diffmap true

printf '[%s] Matched hard11 50k/5k ablation pair completed.\n' "$(date -Is)"
