#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_nvarc_good10k_arc15_hard10_${STAMP}}"

CHECKPOINT="${CHECKPOINT:-/media/jcole75/Acer/arc2026-models/pretrained/t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k}"
ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_SOLUTIONS="${ARC15_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
ARC15_HARD10_TASK_IDS="${ARC15_HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/training_logs" "$RUN_ROOT/reload"
exec > >(tee -a "$RUN_ROOT/eval.log") 2>&1

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

if [[ ! -d "$CHECKPOINT" ]]; then
  echo "ERROR: missing checkpoint directory: $CHECKPOINT" >&2
  exit 1
fi
if [[ ! -f "$ARC15_DATA" || ! -f "$ARC15_SOLUTIONS" ]]; then
  echo "ERROR: missing ARC1.5 hard data or solutions." >&2
  echo "  data=$ARC15_DATA" >&2
  echo "  solutions=$ARC15_SOLUTIONS" >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export T5GEMMA2_1B_FAST_BACKEND=transformers
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
export ARC_SUBMISSION_OVERSIZE_GRID_POLICY="${ARC_SUBMISSION_OVERSIZE_GRID_POLICY:-clamp}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-nvarc-good10k-arc15-hard10-$STAMP}"
export WANDB_GROUP="$WANDB_RUN_GROUP"
export WANDB_NAME="${WANDB_NAME:-t5gemma2-1b-nvarc-good10k-arc15-hard10-$STAMP}"
export WANDB_RUN_NAME="$WANDB_NAME"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-eval-ttt-airv}"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
mkdir -p "$WANDB_DIR"

export RUN_NAME="t5gemma2_1b_nvarc_good10k_arc15_hard10_${STAMP}"
export DATA_PATH="$ARC15_DATA"
export ARC_DATA_PATH="$ARC15_DATA"
export SOLUTIONS_PATH="$ARC15_SOLUTIONS"
export TEST_MODE=true
export DETECT_TEST_MODE_ID=false
export TEST_MODE_TASK_IDS="$ARC15_HARD10_TASK_IDS"
export TEST_MODE_NUM_TASKS=10
export TEST_MODE_SAMPLE_SEED=42
export TEST_MODE_TTT_ITEMS=500
export TEST_MODE_INFERENCE_ITEMS=50
export GLOBAL_TTT_ENABLED=true
export SE=1

export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc_ttt_airv_grid
export MODEL_PATHS="$CHECKPOINT"
export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CHECKPOINT"
export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-/media/jcole75/8T/arc2026-models/pretrained}"
export ARC_LOG_DIR="$RUN_ROOT/logs"
export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs"
export RELOAD_PATH="$RUN_ROOT/reload"

export PRETRAINING_EXAMPLES=0
export PRETRAINING_STEPS=0
export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=0
export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=0
export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=false

export T5GEMMA2_1B_TTT_ENABLED=true
export T5GEMMA2_1B_AIRV_ENABLED=true
export T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP=500
export T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP=500
export T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP=500
export T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM=50
export T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM=50
export T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM=50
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

export T5GEMMA2_1B_MAX_INPUT_LENGTH=8192
export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
export T5GEMMA2_1B_LEFT_TRUNCATION=true
export T5GEMMA2_1B_GENERATION_USE_CACHE=true
export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
export T5GEMMA2_1B_TRAIN_BATCH_SIZE=1
export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=2
export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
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
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-24}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
phase=eval
checkpoint=$CHECKPOINT
data_path=$ARC15_DATA
solutions_path=$ARC15_SOLUTIONS
task_ids=$ARC15_HARD10_TASK_IDS
ttt_items_per_group=500
inference_items_per_test_item=50
support_pair_mode=original
max_input_length=8192
train_batch_size=1
gradient_accumulation_steps=2
eval_batch_size=20
generation_use_cache=true
oversize_grid_policy=$ARC_SUBMISSION_OVERSIZE_GRID_POLICY
EOF

echo "======================================================================"
echo "[$(date -Is)] T5Gemma2 1B NVARC good10k ARC1.5 hard10 eval"
echo "run_root=$RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "data=$ARC15_DATA"
echo "tasks=$ARC15_HARD10_TASK_IDS"
echo "settings: ttt=500/group airv=50/test-item input=8192 bs=1 ga=2 eval_bs=20 cache=true"
echo "======================================================================"

"$PYTHON_BIN" -m src.main_implicit_grid_search \
  --report-prefix "t5gemma2_1b_nvarc_good10k_arc15_hard10_${STAMP}" \
  --title "T5Gemma2 1B NVARC good10k ARC1.5 hard10" \
  --run-title "t5gemma2_1b_nvarc_good10k_arc15_hard10_combo{combo_id}" \
  2>&1 | tee "$RUN_ROOT/grid.log"

if [[ -f submission.json ]]; then
  cp submission.json "$RUN_ROOT/submission.json"
fi
if [[ -d scoring_visualizations ]]; then
  mkdir -p "$RUN_ROOT/scoring_visualizations"
  cp -a scoring_visualizations/. "$RUN_ROOT/scoring_visualizations/"
fi

echo "[$(date -Is)] Finished T5Gemma2 1B NVARC good10k ARC1.5 hard10 eval"
