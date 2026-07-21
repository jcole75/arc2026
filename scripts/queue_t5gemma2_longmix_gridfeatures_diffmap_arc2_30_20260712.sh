#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_ROOT="${MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
CHUNK_INDEX="${T5GEMMA_CHUNK_INDEX:-119}"
STAMP="${T5GEMMA_GRID_FEATURES_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-60}"
GLOBAL_HOLD_FILE="${GLOBAL_HOLD_FILE:-$RUN_BASE/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="t5gemma_gridfeatures_diffmap_arc2_chunk${CHUNK_INDEX}:${STAMP}:$$"
QUEUE_LOG="${QUEUE_LOG:-$RUN_BASE/logs/t5gemma_gridfeatures_diffmap_arc2_chunk${CHUNK_INDEX}_${STAMP}.queue.log}"
HOLD_ACQUIRED=false

cd "$ROOT_DIR"
mkdir -p "$(dirname "$QUEUE_LOG")"
exec > >(tee -a "$QUEUE_LOG") 2>&1

checkpoint_complete() {
  local path="$1"
  [[ -s "$path/adapter_config.json" ]] \
    && ([[ -s "$path/adapter_model.safetensors" ]] || [[ -s "$path/adapter_model.bin" ]]) \
    && [[ -s "$path/tokenizer.json" ]] \
    && [[ -s "$path/tokenizer_config.json" ]]
}

resolve_checkpoint() {
  local preferred="$MODEL_ROOT/chunk_$(printf '%04d' "$CHUNK_INDEX")"
  if checkpoint_complete "$preferred"; then
    printf '%s\n' "$preferred"
    return 0
  fi

  local path
  while IFS= read -r path; do
    if checkpoint_complete "$path"; then
      printf '%s\n' "$path"
      return 0
    fi
  done < <(find "$MODEL_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'chunk_*' -print | sort -r)
  return 1
}

cleanup() {
  if [[ "$HOLD_ACQUIRED" == true ]] && [[ -f "$GLOBAL_HOLD_FILE" ]] && grep -Fq "$HOLD_TOKEN" "$GLOBAL_HOLD_FILE"; then
    rm -f "$GLOBAL_HOLD_FILE"
    printf '[%s] Removed GPU hold: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
  fi
}
trap cleanup EXIT

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

acquire_gpu_hold() {
  mkdir -p "$(dirname "$GLOBAL_HOLD_FILE")"
  while true; do
    local pids
    pids="$(gpu_pids)"
    if [[ -n "$pids" ]]; then
      printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$pids" | tr '\n' ' ')"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if [[ -e "$GLOBAL_HOLD_FILE" ]]; then
      printf '[%s] Existing GPU hold; waiting: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if (set -o noclobber; printf '%s\n' "$HOLD_TOKEN" > "$GLOBAL_HOLD_FILE") 2>/dev/null; then
      HOLD_ACQUIRED=true
      pids="$(gpu_pids)"
      if [[ -z "$pids" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

checkpoint_path="$(resolve_checkpoint)" || {
  echo "ERROR: no complete T5Gemma checkpoint found under $MODEL_ROOT" >&2
  exit 1
}

[[ -s "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json" ]]
[[ -s "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json" ]]
[[ -s "$HOLDOUT_DIR/holdout_ids.txt" ]]

printf '[%s] Queued T5Gemma2 1B longmix ARC2 holdout30 repeat with grid features + diff map.\n' "$(date -Is)"
printf '[%s] Checkpoint: %s\n' "$(date -Is)" "$checkpoint_path"
printf '[%s] Typical settings: TTT=256, AIRV=50/test item, train batch=1, GA=2, eval batch=50, lengths=2048/1024/1024.\n' "$(date -Is)"
printf '[%s] Feature settings: grid head=256, loss=0.2, diff head=128, loss=0.2, dimension support=99.5%%.\n' "$(date -Is)"

acquire_gpu_hold

export ROOT_DIR
export RUN_BASE
export MODEL_ROOT
export HOLDOUT_DIR
export T5GEMMA_GRID_FEATURES_STAMP="$STAMP"
export LONG_EVAL_TTT_ITEMS=256
export LONG_EVAL_AIRV_ITEMS=50
export LONG_EVAL_TRAIN_BATCH_SIZE=1
export LONG_EVAL_GRAD_ACC=2
export LONG_EVAL_BATCH_SIZE=50
export LONG_LOSS_EVAL_BATCH_SIZE=4
export LONG_EVAL_MAX_INPUT_LENGTH=2048
export LONG_EVAL_MAX_TARGET_LENGTH=1024
export LONG_EVAL_MAX_GENERATION_LENGTH=1024
export LONG_EVAL_SUPPORT_PACK_POLICY=anchor_then_left_trunc
export LONG_EVAL_SUPPORT_PAIR_MODE=original
export LONG_EVAL_MODEL_CONFIG=src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc_ttt_airv_grid_features
export LONG_EVAL_WANDB_GROUP=t5gemma2-1b-longmix-gridfeatures-diffmap
export WANDB_MODE="${WANDB_MODE:-online}"
export ARC_SAFE_UNIFORM_CROP=1
export T5GEMMA2_1B_SAFE_UNIFORM_CROP=1
export T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP=1
export ARC_FINAL_SCORING_VISUALS=1
unset ARC_INTERMEDIATE_SCORING_VISUALS

chunk_number="${CHUNK_INDEX#0}"
bash scripts/run_t5gemma2_longmix_chunk_eval_once.sh "$chunk_number" none "$STAMP"

printf '[%s] T5Gemma2 grid-feature + diff-map ARC2 holdout30 repeat completed.\n' "$(date -Is)"
