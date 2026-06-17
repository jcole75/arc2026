#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs/20260614_t5gemma1b_colorrow_trainer_batch_smoke}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/Acer/arc2026-models/pretrained}"
BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-1200}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-4096}"
PRETRAINING_STEPS="${PRETRAINING_STEPS:-12}"
BATCHES_CSV="${BATCHES_CSV:-4,8,16,32}"

cd "$ROOT_DIR"
mkdir -p "$RUN_BASE" "$MODEL_BASE"

IFS=',' read -r -a BATCHES <<< "$BATCHES_CSV"

for raw_batch in "${BATCHES[@]}"; do
  batch="$(echo "$raw_batch" | tr -d '[:space:]')"
  [[ -n "$batch" ]] || continue
  stamp="20260614_t5gemma1b_colorrow_trainer_smoke_bs${batch}_in${MAX_INPUT_LENGTH}"
  run_root="$RUN_BASE/bs${batch}"
  subdir="t5gemma2_1b_numericchars_nvarc_colorrow_trainer_smoke_bs${batch}_in${MAX_INPUT_LENGTH}_20260614"
  mkdir -p "$run_root"
  echo "======================================================================"
  echo "[$(date -Is)] Trainer smoke batch=$batch max_input=$MAX_INPUT_LENGTH steps=$PRETRAINING_STEPS examples=$PRETRAINING_EXAMPLES"
  echo "run_root=$run_root"
  echo "pretrain_subdir=$subdir"
  echo "======================================================================"
  (
    export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
    export PYTHONUNBUFFERED=1
    export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
    export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
    export ARC_DISABLE_UNSLOTH_IMPORT=1
    export T5GEMMA2_1B_FAST_BACKEND=transformers
    export TOKENIZERS_PARALLELISM=false
    export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

    export DATA_PATH="$ROOT_DIR/data/arc-agi-1-5_challenges.json"
    export ARC_DATA_PATH="$DATA_PATH"
    export TEST_MODE=true
    export DETECT_TEST_MODE_ID=false
    export TEST_MODE_NUM_TASKS=1
    export TEST_MODE_SAMPLE_SEED=42
    export TEST_MODE_TTT_ITEMS=0
    export TEST_MODE_INFERENCE_ITEMS=0
    export GLOBAL_TTT_ENABLED=false
    export SE=1

    export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc
    export MODEL_PATHS="$BASE_MODEL"
    export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$BASE_MODEL"
    export T5GEMMA2_1B_TTT_ENABLED=false
    export T5GEMMA2_1B_AIRV_ENABLED=false

    export ARC_PRETRAINED_DIR="$MODEL_BASE"
    export ARC_LOG_DIR="$run_root/logs"
    export ARC_TRAINING_LOG_DIR="$run_root/training_logs"
    export RELOAD_PATH="$run_root/reload"
    export PRETRAINING_FORCE_OVERWRITE=true

    export PRETRAINING_EXAMPLES
    export PRETRAINING_STEPS
    export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
    export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
    export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$subdir"
    export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=color_row
    export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
    export T5GEMMA2_1B_NVARC_HF_DATASET="${T5GEMMA2_1B_NVARC_HF_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}"
    export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER=4096
    export T5GEMMA2_1B_NVARC_PRETRAIN_SEED=42
    export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true

    export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$batch"
    export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
    export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
    export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
    # The main pipeline still performs one zero-shot inference item after the
    # pretraining hook. Keep that unrelated tail work tiny for smoke tests.
    export T5GEMMA2_1B_MAX_GENERATION_LENGTH=4
    export T5GEMMA2_1B_SINGLE_CHAR_MIN_NEW_TOKENS=1
    export T5GEMMA2_1B_LEFT_TRUNCATION=true
    export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=true
    export T5GEMMA2_1B_SAVE_STEPS=5000
    export T5GEMMA2_1B_LOGGING_STEPS=10
    export SAVE_TOTAL_LIMIT=1
    export TOTAL_TIME_HOURS=6
    export BUFFER_TIME_MINUTES=5

    "$PYTHON_BIN" -m src.main
  ) 2>&1 | tee "$run_root/run.log"
done

summary="$RUN_BASE/summary.tsv"
{
  printf "batch\tstatus\ttrain_tokens_per_second\tlast_step_line\n"
  for raw_batch in "${BATCHES[@]}"; do
    batch="$(echo "$raw_batch" | tr -d '[:space:]')"
    [[ -n "$batch" ]] || continue
    log="$RUN_BASE/bs${batch}/run.log"
    status="missing"
    tokens=""
    line=""
    if [[ -f "$log" ]]; then
      if grep -q "CUDA out of memory\\|RuntimeError:.*out of memory" "$log"; then
        status="oom"
      elif grep -q "Training completed" "$log"; then
        status="ok"
      elif grep -q "\\[Train\\].*step=10" "$log"; then
        status="partial_ok"
      else
        status="unknown"
      fi
      line="$(grep "\\[Train\\].*step=10" "$log" | tail -1 || true)"
      tokens="$(grep -o "train_tokens_per_second': '[0-9.]*" "$log" | tail -1 | sed "s/.*'//" || true)"
    fi
    printf "%s\t%s\t%s\t%s\n" "$batch" "$status" "$tokens" "$line"
  done
} | tee "$summary"

echo "Summary: $summary"
