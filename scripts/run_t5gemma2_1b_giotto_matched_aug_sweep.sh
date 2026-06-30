#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
STAMP="${T5GEMMA2_GIOTTO_MATCHED_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SMOKE_TASK_IDS="${SMOKE_TASK_IDS:-16de56c4}"
SMOKE_NUM_TASKS="${SMOKE_NUM_TASKS:-1}"
FULL_TASK_IDS="${FULL_TASK_IDS:-$(paste -sd, "$HOLDOUT_DIR/holdout_ids.txt")}"
FULL_NUM_TASKS="${FULL_NUM_TASKS:-30}"
RUN_FULL_AFTER_SMOKES="${RUN_FULL_AFTER_SMOKES:-true}"

cd "$ROOT_DIR"
mkdir -p logs
MASTER_LOG="logs/t5gemma2_1b_giotto_matched_aug_sweep_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] T5Gemma2 1B Giotto matched-augmentation sweep started"
echo "root=$ROOT_DIR"
echo "holdout=$HOLDOUT_DIR"
echo "smoke_task_ids=$SMOKE_TASK_IDS"
echo "full_num_tasks=$FULL_NUM_TASKS"
echo "master_log=$MASTER_LOG"

base_env=(
  DATA_PATH="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
  T5GEMMA2_GIOTTO_CHECKPOINTS=chunk_0035
  T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=12
  T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=4
  T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=48
  T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=48
  T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=true
  T5GEMMA2_1B_GIOTTO_SCORING_BATCH_SIZE=16
  T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS=3
  T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS=3
  T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=256
  T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4=true
  T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING=false
  T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=24
  T5GEMMA2_1B_GIOTTO_OOM_RETRIES=3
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

# Decode-only smoke: stress generation/scoring batch size with the matched
# view/beam/candidate pool. This isolates inference memory/speed.
run_case "smoke_decode_v12_b4_evalbs24" \
  T5GEMMA2_GIOTTO_SMOKE_STAMP="matched_${STAMP}_smoke_decode_evalbs24" \
  TEST_MODE_TASK_IDS="$SMOKE_TASK_IDS" \
  TEST_MODE_NUM_TASKS="$SMOKE_NUM_TASKS" \
  T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT=true

# TTT smoke: stress larger task-local TTT batches while keeping generation tiny.
# This checks memory/speed without changing the first full matched eval's
# known-good TTT optimizer batch.
run_case "smoke_ttt_bs2_smallgen" \
  T5GEMMA2_GIOTTO_SMOKE_STAMP="matched_${STAMP}_smoke_ttt_bs2" \
  TEST_MODE_TASK_IDS="$SMOKE_TASK_IDS" \
  TEST_MODE_NUM_TASKS="$SMOKE_NUM_TASKS" \
  T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=1 \
  T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=1 \
  T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=2 \
  T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=2 \
  T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false \
  T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=1 \
  T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT=false \
  T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=2 \
  T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1

run_case "smoke_ttt_bs4_smallgen" \
  T5GEMMA2_GIOTTO_SMOKE_STAMP="matched_${STAMP}_smoke_ttt_bs4" \
  TEST_MODE_TASK_IDS="$SMOKE_TASK_IDS" \
  TEST_MODE_NUM_TASKS="$SMOKE_NUM_TASKS" \
  T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=1 \
  T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=1 \
  T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=2 \
  T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=2 \
  T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false \
  T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=1 \
  T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT=false \
  T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=4 \
  T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1

if [[ "$RUN_FULL_AFTER_SMOKES" =~ ^(1|true|yes|on)$ ]]; then
  # Full matched-augmentation run. Keep train batch at the previous best
  # trajectory (batch 1) and use the smoke-tested larger inference batch.
  run_case "full_holdout30_v12_b4_ttt256_evalbs24_trainbs1" \
    T5GEMMA2_GIOTTO_SMOKE_STAMP="matched_${STAMP}_full_holdout30_v12_b4_ttt256_evalbs24_trainbs1" \
    TEST_MODE_TASK_IDS="$FULL_TASK_IDS" \
    TEST_MODE_NUM_TASKS="$FULL_NUM_TASKS" \
    T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT=false \
    T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=1 \
    T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1
else
  echo "[$(date -Is)] RUN_FULL_AFTER_SMOKES=$RUN_FULL_AFTER_SMOKES; not launching full run."
fi

echo "[$(date -Is)] T5Gemma2 1B Giotto matched-augmentation sweep complete"
