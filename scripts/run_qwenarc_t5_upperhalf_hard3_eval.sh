#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-qwenarc_t5_upperhalf_hard3_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"
REPO_ID="${QWENARC_T5_REPO_ID:-mindware/qwenarc-t5-4e2d16t-qwen4b-sft139-step27200-upperhalf}"
CACHE_DIR="${HF_CACHE_DIR:-/media/jcole75/8T/hf_cache}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT" "$CACHE_DIR"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HOME="$CACHE_DIR"
export HF_HUB_CACHE="$CACHE_DIR/hub"
export QWENARC_T5_REPO_ID="$REPO_ID"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

CHALLENGES="${CHALLENGES:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
SOLUTIONS="${SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
KEYS_FILE="$RUN_ROOT/hard3_keys.txt"
printf "task_11\ntask_20\ntask_21\n" > "$KEYS_FILE"

SNAPSHOT_PATH="$(
  "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import snapshot_download

repo = os.environ["QWENARC_T5_REPO_ID"]
cache_dir = os.environ["HF_HOME"]
print(snapshot_download(repo, token=True, cache_dir=cache_dir))
PY
)"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
repo_id=$REPO_ID
snapshot_path=$SNAPSHOT_PATH
challenges=$CHALLENGES
solutions=$SOLUTIONS
keys_file=$KEYS_FILE
color_augs=${QWENARC_T5_COLOR_AUGS:-4}
train_steps=${QWENARC_T5_TRAIN_STEPS:-256}
learning_rate=${QWENARC_T5_LEARNING_RATE:-5e-4}
max_source_tokens=${QWENARC_T5_MAX_SOURCE_TOKENS:-8192}
max_new_tokens=${QWENARC_T5_MAX_NEW_TOKENS:-930}
encoding_note=NVARC chat-style exact 16-token tokenizer, not T5Gemma digits-holdout numericchars pretraining encoding.
EOF

echo "======================================================================"
echo "[$(date -Is)] QwenARC-T5 upper-half hard-3 eval"
echo "run_root=$RUN_ROOT"
echo "snapshot=$SNAPSHOT_PATH"
echo "color_augs=${QWENARC_T5_COLOR_AUGS:-4} train_steps=${QWENARC_T5_TRAIN_STEPS:-256}"
echo "======================================================================"

export PYTHONPATH="$SNAPSHOT_PATH:$PYTHONPATH"
"$PYTHON_BIN" "$SNAPSHOT_PATH/eval_qwenarc_t5_10item.py" \
  --model-manifest "$SNAPSHOT_PATH/qwenarc_t5_config.json" \
  --challenges "$CHALLENGES" \
  --solutions "$SOLUTIONS" \
  --keys-file "$KEYS_FILE" \
  --limit 3 \
  --output-dir "$RUN_ROOT" \
  --color-augs "${QWENARC_T5_COLOR_AUGS:-4}" \
  --train-steps "${QWENARC_T5_TRAIN_STEPS:-256}" \
  --learning-rate "${QWENARC_T5_LEARNING_RATE:-5e-4}" \
  --max-source-tokens "${QWENARC_T5_MAX_SOURCE_TOKENS:-8192}" \
  --max-new-tokens "${QWENARC_T5_MAX_NEW_TOKENS:-930}" \
  --seed "${QWENARC_T5_SEED:-20260522}" \
  --log-every "${QWENARC_T5_LOG_EVERY:-8}" \
  2>&1 | tee "$RUN_ROOT/run.log"
