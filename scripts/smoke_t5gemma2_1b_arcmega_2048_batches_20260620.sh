#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_arcmega_2048_batch_smoke_${STAMP}}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
CHECKPOINT="${CHECKPOINT:-$MODEL_BASE/t5gemma2_1b_numericchars_arcmega_good10k_20260619_180901}"

HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
TASK_IDS="${TASK_IDS:-16b78196}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-2048}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
MAX_GENERATION_LENGTH="${MAX_GENERATION_LENGTH:-1024}"

cd "$ROOT_DIR" || exit 1
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/smoke.log") 2>&1

if [[ -f "$ROOT_DIR/.env" && ! "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

base_env() {
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export T5GEMMA2_1B_FAST_BACKEND=transformers
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
  export ARC_ENABLE_WANDB=false
  export WANDB_MODE=disabled
  mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
}

run_probe() {
  local label="$1"
  local ttt_items="$2"
  local inf_items_per_test_item="$3"
  local train_bs="$4"
  local grad_acc="$5"
  local eval_bs="$6"
  local phase_root="$RUN_ROOT/$label"

  mkdir -p "$phase_root/logs" "$phase_root/training_logs" "$phase_root/reload"
  base_env

  export RUN_NAME="t5gemma2_1b_arcmega_2048_smoke_${label}_${STAMP}"
  export DATA_PATH="$ARC2_DATA"
  export ARC_DATA_PATH="$ARC2_DATA"
  export SOLUTIONS_PATH="$ARC2_SOLUTIONS"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_TASK_IDS="$TASK_IDS"
  export TEST_MODE_NUM_TASKS=1
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS="$ttt_items"
  export TEST_MODE_INFERENCE_ITEMS="$inf_items_per_test_item"
  export GLOBAL_TTT_ENABLED=true
  unset ARC_PRETRAIN_ONLY
  unset ARC_EXIT_AFTER_PRETRAINING
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc_ttt_airv_grid
  export MODEL_PATHS="$CHECKPOINT"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CHECKPOINT"
  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$phase_root/logs"
  export ARC_TRAINING_LOG_DIR="$phase_root/training_logs"
  export RELOAD_PATH="$phase_root/reload"

  export PRETRAINING_EXAMPLES=0
  export PRETRAINING_STEPS=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=0
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=false

  export T5GEMMA2_1B_TTT_ENABLED=true
  export T5GEMMA2_1B_AIRV_ENABLED=true
  export T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_items_per_test_item"
  export T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_items_per_test_item"
  export T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_items_per_test_item"
  export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
  export T5GEMMA2_1B_TASK_GROUP_SIZE=1
  export T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS=true
  export T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS=false
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=false
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false

  export T5GEMMA2_1B_EARLY_STOP_ENABLED=false
  export T5GEMMA2_1B_EARLY_STOP_TRAIN_UNTIL_STOP=false
  export T5GEMMA2_1B_EARLY_STOP_MAX_STEPS=0
  export T5GEMMA2_1B_MAX_STEPS=-1

  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_GENERATION_LENGTH"
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_GENERATION_USE_CACHE=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$train_bs"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$grad_acc"
  export T5GEMMA2_1B_EVAL_BATCH_SIZE="$eval_bs"
  export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false
  export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
  export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
  export T5GEMMA2_1B_LEARNING_RATE=5e-5
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=true
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=embed_tokens,lm_head
  export T5GEMMA2_1B_SAVE_STEPS=1000
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export T5GEMMA2_1B_LOGGING_STEPS=10
  export TOTAL_TIME_HOURS=2
  export BUFFER_TIME_MINUTES=5

  cat > "$phase_root/experiment_manifest.txt" <<EOF
label=$label
checkpoint=$CHECKPOINT
task_ids=$TASK_IDS
ttt_items_per_group=$ttt_items
inference_items_per_test_item=$inf_items_per_test_item
max_input_length=$MAX_INPUT_LENGTH
max_target_length=$MAX_TARGET_LENGTH
max_generation_length=$MAX_GENERATION_LENGTH
left_truncation=true
generation_use_cache=true
train_batch_size=$train_bs
gradient_accumulation_steps=$grad_acc
eval_batch_size=$eval_bs
EOF

  echo "======================================================================"
  echo "[$(date -Is)] probe=$label ttt=$ttt_items inf_per_test=$inf_items_per_test_item train_bs=$train_bs grad_acc=$grad_acc eval_bs=$eval_bs"
  echo "run_dir=$phase_root"
  echo "======================================================================"
  local start_ts end_ts status elapsed
  start_ts="$(date +%s)"
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "t5gemma2_1b_arcmega_2048_smoke_${label}_${STAMP}" \
    --title "T5Gemma2 1B arcmega 2048 smoke ${label}" \
    --run-title "t5gemma2_1b_arcmega_2048_smoke_${label}_combo{combo_id}" \
    2>&1 | tee "$phase_root/run.log"
  status="${PIPESTATUS[0]}"
  end_ts="$(date +%s)"
  elapsed="$((end_ts - start_ts))"
  echo "[$(date -Is)] probe=$label status=$status elapsed_seconds=$elapsed"
  echo "$label,$status,$elapsed,$ttt_items,$inf_items_per_test_item,$train_bs,$grad_acc,$eval_bs" >> "$RUN_ROOT/probe_summary.csv"
  return "$status"
}

echo "label,status,elapsed_seconds,ttt_items,inf_items_per_test_item,train_bs,grad_acc,eval_bs" > "$RUN_ROOT/probe_summary.csv"
run_selected_probe() {
  case "$1" in
    ttt_bs2_inf1) run_probe "ttt_bs2_inf1" 32 1 2 1 1 || true ;;
    ttt_bs2_inf50) run_probe "ttt_bs2_inf50" 32 50 2 1 50 || true ;;
    ttt_bs2_inf25) run_probe "ttt_bs2_inf25" 32 50 2 1 25 || true ;;
    ttt_bs3_inf1) run_probe "ttt_bs3_inf1" 32 1 3 1 1 || true ;;
    ttt_bs4_inf1) run_probe "ttt_bs4_inf1" 32 1 4 1 1 || true ;;
    inf_bs50_cache) run_probe "inf_bs50_cache" 0 50 1 1 50 || true ;;
    *)
      echo "Unknown smoke probe: $1" >&2
      return 1
      ;;
  esac
}

echo "[$(date -Is)] T5Gemma2 1B 2048 batch smoke start"
echo "run_root=$RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "task_ids=$TASK_IDS"
echo "gpu=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits | head -1)"

IFS=',' read -r -a selected_probes <<< "${SMOKE_PROBES:-ttt_bs2_inf1,ttt_bs4_inf1,inf_bs50_cache}"
for probe_name in "${selected_probes[@]}"; do
  probe_name="$(echo "$probe_name" | xargs)"
  [[ -z "$probe_name" ]] && continue
  run_selected_probe "$probe_name"
done

echo "[$(date -Is)] smoke complete"
cat "$RUN_ROOT/probe_summary.csv"
