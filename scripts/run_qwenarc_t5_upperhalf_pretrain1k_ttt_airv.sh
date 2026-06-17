#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-qwenarc_t5_upperhalf_pretrain1k_ttt256_airv50_hard3_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT"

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
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-qwenarc-t5}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
export WANDB_RUN_NAME="$WANDB_NAME"
export WANDB_TAGS="${WANDB_TAGS:-qwenarc-t5,upperhalf,pretrain1k,hard3}"

PRETRAIN_STEPS="${QWENARC_T5_PRETRAIN_STEPS:-1000}"
PRETRAIN_POOL="${QWENARC_T5_PRETRAIN_POOL_RECORDS:-50000}"
PRETRAIN_GA="${QWENARC_T5_PRETRAIN_GRAD_ACCUM:-2}"
TTT_STEPS="${QWENARC_T5_TTT_STEPS:-256}"
INFERENCE_ITEMS="${QWENARC_T5_INFERENCE_ITEMS:-50}"
EVAL_BATCH_SIZE="${QWENARC_T5_EVAL_BATCH_SIZE:-4}"
MAX_SOURCE_TOKENS="${QWENARC_T5_MAX_SOURCE_TOKENS:-8192}"
MAX_NEW_TOKENS="${QWENARC_T5_MAX_NEW_TOKENS:-930}"
PRETRAIN_LR="${QWENARC_T5_PRETRAIN_LR:-5e-4}"
TTT_LR="${QWENARC_T5_TTT_LR:-5e-4}"
COLOR_AUGS="${QWENARC_T5_COLOR_AUGS:-4}"
TASK_IDS="${QWENARC_T5_TASK_IDS:-task_11,task_20,task_21}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
repo_id=${QWENARC_T5_REPO_ID:-mindware/qwenarc-t5-4e2d16t-qwen4b-sft139-step27200-upperhalf}
dataset=${QWENARC_T5_PRETRAIN_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}
pretrain_steps=$PRETRAIN_STEPS
pretrain_pool_records=$PRETRAIN_POOL
pretrain_grad_accum=$PRETRAIN_GA
pretrain_lr=$PRETRAIN_LR
ttt_steps=$TTT_STEPS
inference_items=$INFERENCE_ITEMS
eval_batch_size=$EVAL_BATCH_SIZE
color_augs=$COLOR_AUGS
max_source_tokens=$MAX_SOURCE_TOKENS
max_new_tokens=$MAX_NEW_TOKENS
task_ids=$TASK_IDS
encoding_note=NVARC chat-style exact 16-token tokenizer; seq2seq CE training, custom QwenARC model plumbing.
EOF

echo "======================================================================"
echo "[$(date -Is)] QwenARC-T5 upper-half pretrain+TTT/AIRV hard-3"
echo "run_root=$RUN_ROOT"
echo "settings: pretrain_steps=$PRETRAIN_STEPS pool=$PRETRAIN_POOL ga=$PRETRAIN_GA ttt=$TTT_STEPS airv=$INFERENCE_ITEMS eval_bs=$EVAL_BATCH_SIZE max_source=$MAX_SOURCE_TOKENS"
echo "======================================================================"

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not launching."
  exit 0
fi

set +e
"$PYTHON_BIN" "$ROOT_DIR/scripts/pretrain_qwenarc_t5_then_eval.py" \
  --repo-id "${QWENARC_T5_REPO_ID:-mindware/qwenarc-t5-4e2d16t-qwen4b-sft139-step27200-upperhalf}" \
  --cache-dir "$HF_HOME" \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --dataset "${QWENARC_T5_PRETRAIN_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}" \
  --pretrain-pool-records "$PRETRAIN_POOL" \
  --pretrain-steps "$PRETRAIN_STEPS" \
  --pretrain-grad-accum "$PRETRAIN_GA" \
  --pretrain-lr "$PRETRAIN_LR" \
  --challenges "${QWENARC_T5_CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}" \
  --solutions "${QWENARC_T5_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}" \
  --task-ids "$TASK_IDS" \
  --color-augs "$COLOR_AUGS" \
  --ttt-steps "$TTT_STEPS" \
  --ttt-lr "$TTT_LR" \
  --inference-items "$INFERENCE_ITEMS" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --max-source-tokens "$MAX_SOURCE_TOKENS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --seed "${QWENARC_T5_SEED:-20260522}" \
  --log-every "${QWENARC_T5_LOG_EVERY:-20}" \
  2>&1 | tee "$RUN_ROOT/run.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] QwenARC-T5 pretrain+eval finished with status=$status"
exit "$status"
