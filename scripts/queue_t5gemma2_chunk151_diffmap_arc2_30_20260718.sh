#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_ROOT="${MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_r64_continue_20260714}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
CHUNK_INDEX=151
STAMP="${T5GEMMA_DIFFMAP_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-60}"
GLOBAL_HOLD_FILE="${GLOBAL_HOLD_FILE:-$RUN_BASE/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="t5gemma_diffmap_arc2_chunk${CHUNK_INDEX}:${STAMP}:$$"
QUEUE_LOG="${QUEUE_LOG:-$RUN_BASE/logs/t5gemma_diffmap_arc2_chunk${CHUNK_INDEX}_${STAMP}.queue.log}"
HOLD_ACQUIRED=false

cd "$ROOT_DIR"
mkdir -p "$(dirname "$QUEUE_LOG")"
exec > >(tee -a "$QUEUE_LOG") 2>&1

checkpoint_path="$MODEL_ROOT/chunk_$(printf '%04d' "$CHUNK_INDEX")"

checkpoint_complete() {
  local path="$1"
  [[ -s "$path/adapter_config.json" ]] \
    && ([[ -s "$path/adapter_model.safetensors" ]] || [[ -s "$path/adapter_model.bin" ]]) \
    && [[ -s "$path/tokenizer.json" ]] \
    && [[ -s "$path/tokenizer_config.json" ]]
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

if ! checkpoint_complete "$checkpoint_path"; then
  echo "ERROR: pinned checkpoint is incomplete: $checkpoint_path" >&2
  exit 1
fi

[[ -s "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json" ]]
[[ -s "$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json" ]]
[[ -s "$HOLDOUT_DIR/holdout_ids.txt" ]]

printf '[%s] Queued T5Gemma2 diffmap-only eval on pinned chunk 151 (step 1,887,500).\n' "$(date -Is)"
printf '[%s] Checkpoint: %s\n' "$(date -Is)" "$checkpoint_path"
printf '[%s] Protocol: ARC2 holdout30, TTT=256, AIRV=50/test item, train batch=1, GA=2, eval batch=50, lengths=2048/1024/1024.\n' "$(date -Is)"
printf '[%s] Feature settings: diffmap enabled (head=128, loss=0.2, positive weight=2.0); grid features disabled.\n' "$(date -Is)"

acquire_gpu_hold

export ROOT_DIR
export RUN_BASE
export MODEL_ROOT
export HOLDOUT_DIR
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
export LONG_EVAL_MODEL_CONFIG=src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc_ttt_airv_diffmap
export LONG_EVAL_WANDB_GROUP=t5gemma2-1b-longmix-diffmap-only
export WANDB_MODE="${WANDB_MODE:-online}"
export ARC_SAFE_UNIFORM_CROP=1
export T5GEMMA2_1B_SAFE_UNIFORM_CROP=1
export T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP=1
export ARC_FINAL_SCORING_VISUALS=1
unset ARC_INTERMEDIATE_SCORING_VISUALS

bash scripts/run_t5gemma2_longmix_chunk_eval_once.sh "$CHUNK_INDEX" none "chunk151_diffmap_${STAMP}"

printf '[%s] T5Gemma2 chunk 151 diffmap-only ARC2 holdout30 eval completed.\n' "$(date -Is)"
