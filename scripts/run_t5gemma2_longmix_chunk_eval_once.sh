#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_ROOT="${MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"

if (( $# < 1 )); then
  echo "usage: $0 CHUNK_INDEX [WAIT_SESSION] [STAMP]" >&2
  exit 2
fi

chunk_index="$1"
wait_session="${2:-none}"
stamp="${3:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! "$chunk_index" =~ ^[0-9]+$ ]]; then
  echo "ERROR: CHUNK_INDEX must be numeric: $chunk_index" >&2
  exit 2
fi

chunk_name="$(printf 'chunk_%04d' "$chunk_index")"
step=$(( chunk_index * 12500 ))
step_padded="$(printf '%07d' "$step")"
model_path="$MODEL_ROOT/$chunk_name"
run_root="$RUN_BASE/t5gemma2_1b_longmix_chunk${chunk_index}_arc2_30_tttairv_bs1ga2_${stamp}"

cd "$ROOT_DIR"
mkdir -p "$run_root"
exec > >(tee -a "$run_root/eval.log") 2>&1

if [[ "$wait_session" != "none" && -n "$wait_session" ]]; then
  while tmux has-session -t "$wait_session" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$wait_session' to finish before $chunk_name eval..."
    sleep "${WAIT_POLL_SECONDS:-300}"
  done
fi

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  :
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

if [[ ! -f "$model_path/adapter_model.safetensors" && ! -f "$model_path/adapter_model.bin" ]]; then
  echo "ERROR: missing adapter weights for $chunk_name at $model_path" >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
export WANDB_DIR="${WANDB_DIR:-$run_root/wandb}"
export ARC_SAFE_UNIFORM_CROP="${ARC_SAFE_UNIFORM_CROP:-1}"
export T5GEMMA2_1B_SAFE_UNIFORM_CROP="${T5GEMMA2_1B_SAFE_UNIFORM_CROP:-$ARC_SAFE_UNIFORM_CROP}"
export T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP="${T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP:-$ARC_SAFE_UNIFORM_CROP}"
mkdir -p "$WANDB_DIR"

echo "[$(date -Is)] Starting $chunk_name ARC2 holdout30 TTT/AIRV eval"
echo "run_root=$run_root"
echo "model=$model_path"
echo "step=$step"
echo "safe_uniform_crop=$ARC_SAFE_UNIFORM_CROP"

"$PYTHON_BIN" scripts/long_pretrain_eval_harness.py \
  --run-root "$run_root/checkpoint_evals" \
  --base-model "$BASE_MODEL" \
  --checkpoint-root "$MODEL_ROOT" \
  --eval-steps "$step" \
  --checkpoint-specs "$step=$model_path" \
  --data-path "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions-path "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids-file "$HOLDOUT_DIR/holdout_ids.txt" \
  --num-tasks 30 \
  --ttt-items "${LONG_EVAL_TTT_ITEMS:-500}" \
  --inference-items-per-test-item "${LONG_EVAL_AIRV_ITEMS:-50}" \
  --train-batch-size "${LONG_EVAL_TRAIN_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${LONG_EVAL_GRAD_ACC:-2}" \
  --eval-batch-size "${LONG_EVAL_BATCH_SIZE:-50}" \
  --loss-eval-batch-size "${LONG_LOSS_EVAL_BATCH_SIZE:-4}" \
  --max-input-length "${LONG_EVAL_MAX_INPUT_LENGTH:-2048}" \
  --max-target-length "${LONG_EVAL_MAX_TARGET_LENGTH:-1024}" \
  --max-generation-length "${LONG_EVAL_MAX_GENERATION_LENGTH:-1024}" \
  --support-pack-policy "${LONG_EVAL_SUPPORT_PACK_POLICY:-anchor_then_left_trunc}" \
  --support-pair-mode "${LONG_EVAL_SUPPORT_PAIR_MODE:-original}" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "${LONG_EVAL_WANDB_GROUP:-t5gemma2-1b-longmix-checkpoint-evals}" \
  --wandb-name "t5gemma2_1b_longmix_chunk${chunk_index}_arc2_30_tttairv_bs1ga2_${stamp}" \
  --wandb-run-id "t5gemma2_1b_longmix_chunk${chunk_index}_arc2_30_tttairv_bs1ga2_${stamp}" \
  --skip-zero-shot

echo "[$(date -Is)] $chunk_name eval complete"
