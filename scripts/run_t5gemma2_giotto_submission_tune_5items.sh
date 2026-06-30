#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
STAMP="${T5GEMMA2_GIOTTO_TUNE_STAMP:-$(date +%Y%m%d_%H%M%S)}"

# Exactly five test outputs from checkpoints that are sometimes solved:
#   7666fa5d_0, 7b0280bc_0, b6f77b65_0, b6f77b65_1, b6f77b65_2
DIAGNOSTIC_TASK_IDS="${DIAGNOSTIC_TASK_IDS:-7666fa5d,7b0280bc,b6f77b65}"
DIAGNOSTIC_NUM_TASKS="${DIAGNOSTIC_NUM_TASKS:-3}"
RUN_CASES="${RUN_CASES:-baseline_current,chunk49_current,ttt512_bs4_lr5e5,ttt512_bs4_lr2e5,wide32_baseline_ttt256,baseline_ttt256_accstop}"

cd "$ROOT_DIR"
mkdir -p logs
MASTER_LOG="logs/t5gemma2_giotto_submission_tune_5items_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] T5Gemma2 Giotto 5-output submission tuning sweep started"
echo "root=$ROOT_DIR"
echo "holdout=$HOLDOUT_DIR"
echo "diagnostic_task_ids=$DIAGNOSTIC_TASK_IDS"
echo "run_cases=$RUN_CASES"
echo "master_log=$MASTER_LOG"

base_env=(
  DATA_PATH="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
  TEST_MODE=1
  TEST_MODE_TASK_IDS="$DIAGNOSTIC_TASK_IDS"
  TEST_MODE_NUM_TASKS="$DIAGNOSTIC_NUM_TASKS"
  ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true
  T5GEMMA2_1B_SAFE_UNIFORM_CROP=1
  T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP=1
  T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=6
  T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=4
  T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=16
  T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=16
  T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=true
  T5GEMMA2_1B_GIOTTO_SCORING_BATCH_SIZE=16
  T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT=false
  T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS=6
  T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS=4
  T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=256
  T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4=true
  T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING=false
  T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=20
  T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=8
  T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1
  T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED=false
  T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC=
)

run_case() {
  local label="$1"
  shift
  echo
  echo "======================================================================"
  echo "[$(date -Is)] RUN $label"
  echo "======================================================================"
  env "${base_env[@]}" "$@" scripts/run_t5gemma2_1b_giotto_digits_smoke.sh
}

IFS=',' read -r -a cases <<< "$RUN_CASES"
for raw_case in "${cases[@]}"; do
  case_name="${raw_case// /}"
  [[ -z "$case_name" ]] && continue
  case "$case_name" in
    baseline_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050
      ;;
    scoring_identity_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false
      ;;
    scoring_off_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_SCORING_ENABLED=false
      ;;
    ttt128_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=128
      ;;
    ttt128_scoring_identity)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=128 \
        T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false
      ;;
    ttt192_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=192
      ;;
    ttt192_scoring_identity)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=192 \
        T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false
      ;;
    baseline_self2_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_SELF_ENSEMBLE_RUNS=2
      ;;
    chunk49_current)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0049
      ;;
    ttt512_bs4_lr5e5)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=512 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=5e-5
      ;;
    ttt512_bs4_lr2e5)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=512 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=2e-5
      ;;
    ttt512_bs4_lr2e5_lossstop)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=512 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=2e-5 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED=true \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC=loss \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_MODE=min \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_PATIENCE=8 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_WARMUP_STEPS=16 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_MIN_DELTA=0.001
      ;;
    wide32_baseline_ttt256)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=8 \
        T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=32 \
        T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=32
      ;;
    baseline_ttt256_accstop)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED=true \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC=accuracy_pct \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_MODE=max \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_PATIENCE=2 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_WARMUP_STEPS=8 \
        T5GEMMA2_1B_GIOTTO_EARLY_STOP_TARGET=99.9
      ;;
    baseline_ttt256_lr2e5)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=2e-5
      ;;
    baseline_ttt256_bs4_lr5e5)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=5e-5
      ;;
    baseline_ttt256_input3072)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_MAX_INPUT_LENGTH=3072 \
        T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH=3072
      ;;
    baseline_ttt256_bs4_input3072)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_MAX_INPUT_LENGTH=3072 \
        T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH=3072 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=5e-5
      ;;
    wide32_ttt512_bs4_lr2e5)
      run_case "$case_name" \
        T5GEMMA2_GIOTTO_SMOKE_STAMP="tune5_${STAMP}_${case_name}" \
        T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0050 \
        T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=512 \
        T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
        T5GEMMA2_1B_GIOTTO_LEARNING_RATE=2e-5 \
        T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=8 \
        T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=32 \
        T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=32
      ;;
    *)
      echo "ERROR: unknown RUN_CASES entry: $case_name" >&2
      exit 2
      ;;
  esac
done

echo "[$(date -Is)] T5Gemma2 Giotto 5-output submission tuning sweep complete"
