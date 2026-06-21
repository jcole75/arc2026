#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-qwen35_arc_t5_9b2b_pretrain1k_ttt256_airv50_hard3_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"
MODEL_ROOT="${QWEN35_ARC_T5_MODEL_ROOT:-/media/jcole75/8T/arc2026-models/qwen35-arc16}"
ENCODER_DIR="${QWEN35_ARC_T5_ENCODER_DIR:-$MODEL_ROOT/qwen3.5-9b-arc16-textonly}"
DECODER_DIR="${QWEN35_ARC_T5_DECODER_DIR:-$MODEL_ROOT/qwen3.5-2b-arc16-textonly}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT" "$MODEL_ROOT" /media/jcole75/8T/hf_cache /media/jcole75/8T/cache

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/media/jcole75/8T/cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-/media/jcole75/8T/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/media/jcole75/8T/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/media/jcole75/8T/cache/cuda}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-qwen35-arc-t5}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
export WANDB_RUN_NAME="$WANDB_NAME"
export WANDB_TAGS="${WANDB_TAGS:-qwen35,arc-t5,9b-encoder,2b-decoder,pretrain1k,hard3}"

PRETRAIN_STEPS="${QWEN35_ARC_T5_PRETRAIN_STEPS:-1000}"
PRETRAIN_POOL="${QWEN35_ARC_T5_PRETRAIN_POOL_RECORDS:-50000}"
PRETRAIN_BATCH_SIZE="${QWEN35_ARC_T5_PRETRAIN_BATCH_SIZE:-2}"
PRETRAIN_GA="${QWEN35_ARC_T5_PRETRAIN_GRAD_ACCUM:-8}"
PRETRAIN_LR="${QWEN35_ARC_T5_PRETRAIN_LR:-5e-4}"
TTT_STEPS="${QWEN35_ARC_T5_TTT_STEPS:-256}"
TTT_EXAMPLES="${QWEN35_ARC_T5_TTT_EXAMPLES:-256}"
TTT_BATCH_SIZE="${QWEN35_ARC_T5_TTT_BATCH_SIZE:-2}"
TTT_GA="${QWEN35_ARC_T5_TTT_GRAD_ACCUM:-4}"
TTT_LR="${QWEN35_ARC_T5_TTT_LR:-5e-4}"
INFERENCE_ITEMS="${QWEN35_ARC_T5_INFERENCE_ITEMS:-50}"
EVAL_BATCH_SIZE="${QWEN35_ARC_T5_EVAL_BATCH_SIZE:-4}"
MAX_SOURCE_TOKENS="${QWEN35_ARC_T5_MAX_SOURCE_TOKENS:-2048}"
MAX_NEW_TOKENS="${QWEN35_ARC_T5_MAX_NEW_TOKENS:-930}"
COLOR_AUGS="${QWEN35_ARC_T5_COLOR_AUGS:-50}"
TASK_IDS="${QWEN35_ARC_T5_TASK_IDS:-task_11,task_20,task_21}"
CROSS_LAYERS="${QWEN35_ARC_T5_CROSS_ATTENTION_LAYERS:-upper_half}"
PRETRAINED_STATE_PATH="${QWEN35_ARC_T5_PRETRAINED_STATE_PATH:-}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
encoder_repo=${QWEN35_ARC_T5_ENCODER_REPO:-unsloth/Qwen3.5-9B}
decoder_repo=${QWEN35_ARC_T5_DECODER_REPO:-unsloth/Qwen3.5-2B}
encoder_dir=$ENCODER_DIR
decoder_dir=$DECODER_DIR
dataset=${QWEN35_ARC_T5_PRETRAIN_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}
pretrain_steps=$PRETRAIN_STEPS
pretrain_pool_records=$PRETRAIN_POOL
pretrain_batch_size=$PRETRAIN_BATCH_SIZE
pretrain_grad_accum=$PRETRAIN_GA
pretrain_effective_batch=$((PRETRAIN_BATCH_SIZE * PRETRAIN_GA))
pretrain_lr=$PRETRAIN_LR
ttt_steps_fallback=$TTT_STEPS
ttt_examples=$TTT_EXAMPLES
ttt_batch_size=$TTT_BATCH_SIZE
ttt_grad_accum=$TTT_GA
ttt_effective_batch=$((TTT_BATCH_SIZE * TTT_GA))
ttt_lr=$TTT_LR
inference_items=$INFERENCE_ITEMS
eval_batch_size=$EVAL_BATCH_SIZE
color_augs=$COLOR_AUGS
geometric_augs=${QWEN35_ARC_T5_GEOMETRIC_AUGS:-true}
airv_use_ttt_augs=${QWEN35_ARC_T5_AIRV_USE_TTT_AUGS:-true}
max_source_tokens=$MAX_SOURCE_TOKENS
max_new_tokens=$MAX_NEW_TOKENS
task_ids=$TASK_IDS
cross_attention_layers=$CROSS_LAYERS
quantize_backbones_4bit=${QWEN35_ARC_T5_QUANTIZE_BACKBONES_4BIT:-true}
output_logit_adapter=${QWEN35_ARC_T5_OUTPUT_LOGIT_ADAPTER:-true}
train_encoder_embeddings=${QWEN35_ARC_T5_TRAIN_ENCODER_EMBEDDINGS:-false}
train_decoder_embeddings=${QWEN35_ARC_T5_TRAIN_DECODER_EMBEDDINGS:-true}
train_lm_head=${QWEN35_ARC_T5_TRAIN_LM_HEAD:-true}
pretrained_state_path=$PRETRAINED_STATE_PATH
encoding_note=QwenARC exact 16-token chat tokenizer. Qwen3.5 full-attention encoder layers bidirectional; DeltaNet layers remain directional.
EOF

echo "======================================================================"
echo "[$(date -Is)] Qwen3.5 ARC-T5 9B encoder / 2B decoder pretrain+TTT/AIRV"
echo "run_root=$RUN_ROOT"
echo "encoder_dir=$ENCODER_DIR"
echo "decoder_dir=$DECODER_DIR"
echo "settings: pretrain_steps=$PRETRAIN_STEPS pool=$PRETRAIN_POOL bs=$PRETRAIN_BATCH_SIZE ga=$PRETRAIN_GA ttt_examples=$TTT_EXAMPLES ttt_steps_fallback=$TTT_STEPS ttt_bs=$TTT_BATCH_SIZE ttt_ga=$TTT_GA airv=$INFERENCE_ITEMS eval_bs=$EVAL_BATCH_SIZE color_augs=$COLOR_AUGS geometric_augs=${QWEN35_ARC_T5_GEOMETRIC_AUGS:-true} airv_use_ttt_augs=${QWEN35_ARC_T5_AIRV_USE_TTT_AUGS:-true} max_source=$MAX_SOURCE_TOKENS"
if [[ -n "$PRETRAINED_STATE_PATH" ]]; then
  echo "pretrained_state_path=$PRETRAINED_STATE_PATH"
fi
df -h / /media/jcole75/8T 2>/dev/null || true
echo "======================================================================"

if [[ "${QWEN35_ARC_T5_PREPARE_MODELS:-true}" =~ ^(1|true|yes|on)$ ]]; then
  if [[ ! -f "$ENCODER_DIR/model.safetensors.index.json" || "${QWEN35_ARC_T5_FORCE_PREPARE:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "[$(date -Is)] Preparing Qwen3.5 9B ARC-16 text-only encoder."
    "$PYTHON_BIN" "$ROOT_DIR/scripts/prepare_qwen35_arc16_textonly.py" \
      --source-repo "${QWEN35_ARC_T5_ENCODER_REPO:-unsloth/Qwen3.5-9B}" \
      --output "$ENCODER_DIR" \
      --cache-dir "$HF_HOME" \
      --model-max-length "$MAX_SOURCE_TOKENS" \
      --max-generation-length "$MAX_NEW_TOKENS" \
      --max-shard-size-gb "${QWEN35_ARC_T5_MAX_SHARD_SIZE_GB:-5.0}" \
      2>&1 | tee "$RUN_ROOT/prepare_encoder.log"
  fi
  if [[ ! -f "$DECODER_DIR/model.safetensors.index.json" || "${QWEN35_ARC_T5_FORCE_PREPARE:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "[$(date -Is)] Preparing Qwen3.5 2B ARC-16 text-only decoder."
    "$PYTHON_BIN" "$ROOT_DIR/scripts/prepare_qwen35_arc16_textonly.py" \
      --source-repo "${QWEN35_ARC_T5_DECODER_REPO:-unsloth/Qwen3.5-2B}" \
      --output "$DECODER_DIR" \
      --cache-dir "$HF_HOME" \
      --model-max-length "$MAX_SOURCE_TOKENS" \
      --max-generation-length "$MAX_NEW_TOKENS" \
      --max-shard-size-gb "${QWEN35_ARC_T5_MAX_SHARD_SIZE_GB:-5.0}" \
      2>&1 | tee "$RUN_ROOT/prepare_decoder.log"
  fi
fi

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not launching pretrain/eval."
  exit 0
fi

extra_args=()
if [[ "${QWEN35_ARC_T5_GRADIENT_CHECKPOINTING:-false}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--gradient-checkpointing)
fi
if [[ "${QWEN35_ARC_T5_QUANTIZE_BACKBONES_4BIT:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--quantize-backbones-4bit)
fi
if [[ "${QWEN35_ARC_T5_OUTPUT_LOGIT_ADAPTER:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--output-logit-adapter)
fi
if [[ "${QWEN35_ARC_T5_TRAIN_ENCODER_EMBEDDINGS:-false}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--train-encoder-embeddings)
fi
if [[ "${QWEN35_ARC_T5_TRAIN_DECODER_EMBEDDINGS:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--train-decoder-embeddings)
fi
if [[ "${QWEN35_ARC_T5_TRAIN_LM_HEAD:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--train-lm-head)
fi
if [[ "${QWEN35_ARC_T5_GEOMETRIC_AUGS:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--geometric-augs)
fi
if [[ "${QWEN35_ARC_T5_AIRV_USE_TTT_AUGS:-true}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--airv-use-ttt-augs)
fi
if [[ -n "$PRETRAINED_STATE_PATH" ]]; then
  extra_args+=(--pretrained-state-path "$PRETRAINED_STATE_PATH" --skip-pretrain)
fi

set +e
"$PYTHON_BIN" "$ROOT_DIR/scripts/pretrain_qwen35_arc_t5_then_eval.py" \
  --encoder-model-path "$ENCODER_DIR" \
  --decoder-model-path "$DECODER_DIR" \
  --cache-dir "$HF_HOME" \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --dataset "${QWEN35_ARC_T5_PRETRAIN_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}" \
  --pretrain-pool-records "$PRETRAIN_POOL" \
  --pretrain-steps "$PRETRAIN_STEPS" \
  --pretrain-batch-size "$PRETRAIN_BATCH_SIZE" \
  --pretrain-grad-accum "$PRETRAIN_GA" \
  --pretrain-lr "$PRETRAIN_LR" \
  --challenges "${QWEN35_ARC_T5_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}" \
  --solutions "${QWEN35_ARC_T5_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}" \
  --task-ids "$TASK_IDS" \
  --color-augs "$COLOR_AUGS" \
  --ttt-steps "$TTT_STEPS" \
  --ttt-examples "$TTT_EXAMPLES" \
  --ttt-batch-size "$TTT_BATCH_SIZE" \
  --ttt-grad-accum "$TTT_GA" \
  --ttt-lr "$TTT_LR" \
  --inference-items "$INFERENCE_ITEMS" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --max-source-tokens "$MAX_SOURCE_TOKENS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --cross-attention-layers "$CROSS_LAYERS" \
  --attn-implementation "${QWEN35_ARC_T5_ATTN_IMPLEMENTATION:-sdpa}" \
  --seed "${QWEN35_ARC_T5_SEED:-20260616}" \
  --log-every "${QWEN35_ARC_T5_LOG_EVERY:-20}" \
  "${extra_args[@]}" \
  2>&1 | tee "$RUN_ROOT/run.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] Qwen3.5 ARC-T5 pretrain+eval finished with status=$status"
exit "$status"
