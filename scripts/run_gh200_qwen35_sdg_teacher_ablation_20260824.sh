#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm
OVERNIGHT="$ROOT/overnight_20260823"
VENV="$OVERNIGHT/venv_qwen35_train"
BASE="$ROOT/models/Qwen3.5-4B"
INITIAL="$ROOT/models/Qwen3.5-4B-NVARC-ARC2-Aug128plus512-LoRA-6K-LocalCopy-20260824"
CHALLENGES=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
LEARNING_RATE="${SDG_LEARNING_RATE:-5e-6}"
RUN_TAG="${SDG_RUN_TAG:-512}"
RUN_ROOT="$OVERNIGHT/runs/qwen35_4b_sft_gh200/sdg_teacher_ablation_${RUN_TAG}_20260824"

source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$RUN_ROOT"

run_arm() {
  local teacher="$1"
  local dataset="$2"
  local adapter="$ROOT/models/Qwen3.5-4B-NVARC-ARC2-Aug128plus512plusSDG-${teacher}${RUN_TAG}-LoRA-2K-Transformers-20260824"
  local arm="$RUN_ROOT/$teacher"
  mkdir -p "$arm"

  echo "[$(date --iso-8601=seconds)] training teacher=$teacher dataset=$dataset adapter=$adapter"
  python /home/ubuntu/arc2026/scripts/train_qwen35_nvarc_notebook_lora.py \
    --dataset "$dataset" \
    --model-path "$BASE" \
    --output-dir "$adapter" \
    --train-items 512 \
    --max-length 2048 \
    --max-train-tokens 2048 \
    --sample-mode reservoir \
    --seed 20260824 \
    --batch-size 1 \
    --gradient-accumulation-steps 1 \
    --learning-rate "$LEARNING_RATE" \
    --weight-decay 0 \
    --lr-scheduler-type cosine \
    --warmup-ratio 0.03 \
    --lora-r 16 \
    --lora-alpha 32 \
    --lora-dropout 0 \
    --initial-adapter-path "$INITIAL" \
    --log-every-items 64 \
    --finite-check-every-steps 64 \
    --trainer manual \
    --model-backend transformers \
    --loss-mode selective \
    --longest-first \
    --no-shuffle \
    >"$arm/train.log" 2>&1

  echo "[$(date --iso-8601=seconds)] evaluating teacher=$teacher"
  python /home/ubuntu/arc2026/scripts/eval_qwen35_arc_chat_lora.py \
    --model-path "$adapter" \
    --base-model-path "$BASE" \
    --model-backend transformers \
    --challenges "$CHALLENGES" \
    --solutions "$SOLUTIONS" \
    --task-ids 16b78196,16de56c4,221dfab4 \
    --output "$arm/eval_first3.json" \
    --max-length 8192 \
    --max-new-tokens 1024 \
    --temperature 0 \
    --seed 20260824 \
    >"$arm/eval_first3.log" 2>&1
  sha256sum "$adapter/adapter_model.safetensors" "$arm/eval_first3.json" >"$arm/SHA256SUMS"
}

run_arm \
  Qwen \
  "$OVERNIGHT/datasets/sdg/qwen36_mix20_all6_20260824/qwen_nvarc_chat_demo2_aug24.jsonl.gz"
run_arm \
  Lightning \
  "$OVERNIGHT/datasets/sdg/nemotron35_from_qwen_mix20_all6_20260824/qwen_nvarc_chat_demo2_aug24.jsonl.gz"

date --iso-8601=seconds >"$RUN_ROOT/COMPLETE"
echo "[$(date --iso-8601=seconds)] complete"
