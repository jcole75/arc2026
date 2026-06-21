#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SOURCE_RUN_NAME="${SOURCE_RUN_NAME:-t5gemma_2b2b_ul2_numericchars_pretrain1k_ttt256_airv50_hard3_20260617_194521}"
SOURCE_PRETRAINED_CKPT="${SOURCE_PRETRAINED_CKPT:-/media/jcole75/8T/arc2026-models/pretrained/${SOURCE_RUN_NAME}_pretrained}"
ARC2_HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
RUN_NAME="${RUN_NAME:-t5gemma_2b2b_ul2_pretrain1k_arc2_holdout30_ttt256_airv50_cache_bs16_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"

cd "$ROOT_DIR"

if [[ ! -f "$SOURCE_PRETRAINED_CKPT/adapter_config.json" ]]; then
  echo "Missing pretrained adapter checkpoint: $SOURCE_PRETRAINED_CKPT/adapter_config.json" >&2
  exit 1
fi
if [[ ! -f "$ARC2_DATA" ]]; then
  echo "Missing ARC2 holdout challenges: $ARC2_DATA" >&2
  exit 1
fi

ARC2_TASK_IDS="$(paste -sd, "$ARC2_HOLDOUT_DIR/holdout_ids.txt")"

RUN_NAME="$RUN_NAME" \
RUN_ROOT="$RUN_ROOT" \
BASE_MODEL="$SOURCE_PRETRAINED_CKPT" \
PRETRAIN_SUBDIR="${RUN_NAME}_unused_pretrain_skip" \
DATA_PATH="$ARC2_DATA" \
TEST_MODE_TASK_IDS="$ARC2_TASK_IDS" \
TEST_MODE_NUM_TASKS=30 \
TEST_MODE_SAMPLE_SEED=42 \
PRETRAINING_EXAMPLES=0 \
PRETRAINING_STEPS=0 \
T5GEMMA_2B2B_TTT_ITEMS=256 \
T5GEMMA_2B2B_INFERENCE_ITEMS=50 \
T5GEMMA_2B2B_TASK_GROUP_SIZE=1 \
T5GEMMA_2B2B_GROUP_ITEMIZED_TEST_ITEMS=true \
T5GEMMA_2B2B_MAX_INPUT_LENGTH=8192 \
T5GEMMA_2B2B_MAX_TARGET_LENGTH=1024 \
T5GEMMA_2B2B_MAX_GENERATION_LENGTH=1024 \
T5GEMMA_2B2B_TRAIN_BATCH_SIZE=4 \
T5GEMMA_2B2B_GRADIENT_ACCUMULATION_STEPS=1 \
T5GEMMA_2B2B_EVAL_BATCH_SIZE=16 \
T5GEMMA_2B2B_GENERATION_USE_CACHE=true \
T5GEMMA_2B2B_REQUIRE_PRETRAINING_SUCCESS=false \
WANDB_NAME="$RUN_NAME" \
WANDB_TAGS="t5gemma-2b2b-ul2,numericchars,nvarc,arc2,holdout30,eval-only,ttt256,airv50,cache,evalbs16" \
scripts/run_t5gemma_2b2b_ul2_numericchars_pretrain1k_ttt_airv.sh
