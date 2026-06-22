#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"

LONGMIX_ROOT="${LONGMIX_ROOT:-/lambda/nfs/east-3/arc2026-t5gemma-longmix}"
if [[ ! -d "$LONGMIX_ROOT" ]]; then
  LONGMIX_ROOT="${LOCAL_LONGMIX_ROOT:-/media/jcole75/8T/arc2026-runs}"
fi

RUN_ID="${RUN_ID:-t5gemma2_1b_longmix_5m_20260621_lambda}"
BASE_MODEL_INITIAL="${BASE_MODEL_INITIAL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
MODEL_ROOT="${MODEL_ROOT:-$LONGMIX_ROOT/models/pretrained/$RUN_ID}"
RUN_ROOT="${RUN_ROOT:-$LONGMIX_ROOT/runs/${RUN_ID}_recovery_eval_$STAMP}"

HOLDOUT_DIR="${HOLDOUT_DIR:-$LONGMIX_ROOT/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"

DEFAULT_SPECS="0=$BASE_MODEL_INITIAL,12500=$MODEL_ROOT/chunk_0001,25000=$MODEL_ROOT/chunk_0002"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-$DEFAULT_SPECS}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/recovery_eval.log") 2>&1

if [[ -f "$ROOT_DIR/.env" && ! "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing required file: $path" >&2
    exit 1
  fi
}

require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"
require_file "$HOLDOUT_IDS_FILE"

filtered_specs=""
eval_steps=""
IFS=',' read -r -a spec_parts <<< "$CHECKPOINT_SPECS"
for spec in "${spec_parts[@]}"; do
  spec="${spec#"${spec%%[![:space:]]*}"}"
  spec="${spec%"${spec##*[![:space:]]}"}"
  [[ -z "$spec" ]] && continue
  if [[ "$spec" != *=* ]]; then
    echo "ERROR: invalid checkpoint spec '$spec' (expected STEP=PATH)" >&2
    exit 1
  fi
  step="${spec%%=*}"
  path="${spec#*=}"
  if [[ "$path" == /* && ! -e "$path" ]]; then
    echo "Skipping missing checkpoint for step $step: $path"
    continue
  fi
  if [[ -n "$filtered_specs" ]]; then
    filtered_specs+=","
    eval_steps+=","
  fi
  filtered_specs+="$step=$path"
  eval_steps+="$step"
done

if [[ -z "$filtered_specs" ]]; then
  echo "ERROR: no existing checkpoints selected from CHECKPOINT_SPECS=$CHECKPOINT_SPECS" >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export ARC2_DATA ARC2_SOLUTIONS HOLDOUT_IDS_FILE
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$RUN_ID}"

echo "Recovery eval specs: $filtered_specs"
echo "Eval steps: $eval_steps"
echo "Run root: $RUN_ROOT"

"$PYTHON_BIN" scripts/long_pretrain_eval_harness.py \
  --run-root "$RUN_ROOT/checkpoint_evals" \
  --base-model "$BASE_MODEL_INITIAL" \
  --checkpoint-root "$MODEL_ROOT" \
  --eval-steps "$eval_steps" \
  --checkpoint-specs "$filtered_specs" \
  --data-path "$ARC2_DATA" \
  --solutions-path "$ARC2_SOLUTIONS" \
  --task-ids-file "$HOLDOUT_IDS_FILE" \
  --num-tasks "${LONG_EVAL_NUM_TASKS:-30}" \
  --ttt-items "${LONG_EVAL_TTT_ITEMS:-500}" \
  --inference-items-per-test-item "${LONG_EVAL_AIRV_ITEMS:-50}" \
  --train-batch-size "${LONG_EVAL_TRAIN_BATCH_SIZE:-2}" \
  --gradient-accumulation-steps "${LONG_EVAL_GRAD_ACC:-1}" \
  --eval-batch-size "${LONG_EVAL_BATCH_SIZE:-50}" \
  --loss-eval-batch-size "${LONG_LOSS_EVAL_BATCH_SIZE:-4}" \
  --max-input-length "${LONG_EVAL_MAX_INPUT_LENGTH:-2048}" \
  --max-target-length "${LONG_EVAL_MAX_TARGET_LENGTH:-1024}" \
  --max-generation-length "${LONG_EVAL_MAX_GENERATION_LENGTH:-1024}" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_RUN_GROUP" \
  --wandb-name "${LONG_EVAL_WANDB_NAME:-${RUN_ID}_recovery_eval}" \
  --wandb-run-id "${LONG_EVAL_WANDB_RUN_ID:-${RUN_ID}_recovery_eval}"
