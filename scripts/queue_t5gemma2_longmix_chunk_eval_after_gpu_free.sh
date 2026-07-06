#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_ROOT="${MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
HOLD_FILE="${HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
GPU_MEMORY_THRESHOLD_MIB="${GPU_MEMORY_THRESHOLD_MIB:-2048}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-120}"

if (( $# < 1 )); then
  echo "usage: $0 CHUNK_INDEX [STAMP]" >&2
  exit 2
fi

chunk_index="$1"
stamp="${2:-chunk${chunk_index}_ttt500_airv50_queued_$(date +%Y%m%d_%H%M%S)}"

if [[ ! "$chunk_index" =~ ^[0-9]+$ ]]; then
  echo "ERROR: CHUNK_INDEX must be numeric: $chunk_index" >&2
  exit 2
fi

chunk_name="$(printf 'chunk_%04d' "$chunk_index")"
model_path="$MODEL_ROOT/$chunk_name"
if [[ ! -f "$model_path/adapter_model.safetensors" && ! -f "$model_path/adapter_model.bin" ]]; then
  echo "ERROR: missing adapter weights for $chunk_name at $model_path" >&2
  exit 1
fi

mkdir -p "$(dirname "$HOLD_FILE")" "$RUN_BASE/queue_logs"
queue_log="$RUN_BASE/queue_logs/t5gemma2_${chunk_name}_${stamp}.log"
exec > >(tee -a "$queue_log") 2>&1

hold_token="queue_t5gemma2_longmix:${chunk_name}:${stamp}:$$"
cleanup() {
  if [[ -f "$HOLD_FILE" ]] && grep -Fq "$hold_token" "$HOLD_FILE"; then
    rm -f "$HOLD_FILE"
    echo "[$(date -Is)] Removed hold file: $HOLD_FILE"
  fi
}
trap cleanup EXIT

cat > "$HOLD_FILE" <<EOF
Held for queued T5Gemma eval.
token=$hold_token
chunk=$chunk_name
stamp=$stamp
created=$(date -Is)
EOF

echo "[$(date -Is)] Hold file active: $HOLD_FILE"
echo "[$(date -Is)] Queue log: $queue_log"
echo "[$(date -Is)] Waiting for GPU memory <= ${GPU_MEMORY_THRESHOLD_MIB} MiB before starting $chunk_name eval."

while true; do
  used_mib="$(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk 'BEGIN { max = 0 } { if (($1 + 0) > max) max = ($1 + 0) } END { print max }'
  )"
  used_mib="${used_mib:-999999}"
  if (( used_mib <= GPU_MEMORY_THRESHOLD_MIB )); then
    break
  fi
  echo "[$(date -Is)] GPU still busy: ${used_mib} MiB used; polling again in ${GPU_POLL_SECONDS}s."
  sleep "$GPU_POLL_SECONDS"
done

cd "$ROOT_DIR"

export MODEL_ROOT
export RUN_BASE
export ARC_SKIP_DOTENV="${ARC_SKIP_DOTENV:-1}"
export LONG_EVAL_TTT_ITEMS="${LONG_EVAL_TTT_ITEMS:-500}"
export LONG_EVAL_AIRV_ITEMS="${LONG_EVAL_AIRV_ITEMS:-50}"
export LONG_EVAL_TRAIN_BATCH_SIZE="${LONG_EVAL_TRAIN_BATCH_SIZE:-1}"
export LONG_EVAL_GRAD_ACC="${LONG_EVAL_GRAD_ACC:-2}"
export LONG_EVAL_BATCH_SIZE="${LONG_EVAL_BATCH_SIZE:-50}"
export LONG_LOSS_EVAL_BATCH_SIZE="${LONG_LOSS_EVAL_BATCH_SIZE:-4}"
export LONG_EVAL_MAX_INPUT_LENGTH="${LONG_EVAL_MAX_INPUT_LENGTH:-2048}"
export LONG_EVAL_MAX_TARGET_LENGTH="${LONG_EVAL_MAX_TARGET_LENGTH:-1024}"
export LONG_EVAL_MAX_GENERATION_LENGTH="${LONG_EVAL_MAX_GENERATION_LENGTH:-1024}"
export LONG_EVAL_SUPPORT_PACK_POLICY="${LONG_EVAL_SUPPORT_PACK_POLICY:-anchor_then_left_trunc}"
export LONG_EVAL_SUPPORT_PAIR_MODE="${LONG_EVAL_SUPPORT_PAIR_MODE:-original}"
export LONG_EVAL_WANDB_GROUP="${LONG_EVAL_WANDB_GROUP:-t5gemma2-1b-longmix-checkpoint-evals}"
export WANDB_MODE="${WANDB_MODE:-online}"
export ARC_SAFE_UNIFORM_CROP="${ARC_SAFE_UNIFORM_CROP:-1}"
export T5GEMMA2_1B_SAFE_UNIFORM_CROP="${T5GEMMA2_1B_SAFE_UNIFORM_CROP:-$ARC_SAFE_UNIFORM_CROP}"
export T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP="${T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP:-$ARC_SAFE_UNIFORM_CROP}"
export ARC_FINAL_SCORING_VISUALS="${ARC_FINAL_SCORING_VISUALS:-1}"
unset ARC_INTERMEDIATE_SCORING_VISUALS

echo "[$(date -Is)] Starting $chunk_name eval with TTT=${LONG_EVAL_TTT_ITEMS}, AIRV=${LONG_EVAL_AIRV_ITEMS}."
bash scripts/run_t5gemma2_longmix_chunk_eval_once.sh "$chunk_index" none "$stamp"
echo "[$(date -Is)] Finished $chunk_name queued eval."
