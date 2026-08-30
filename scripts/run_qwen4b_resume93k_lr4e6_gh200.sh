#!/usr/bin/env bash
set -euo pipefail

BASE=/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b
SOURCE_RUN="$BASE/runs/nvarc_qwen3_4b_70orig_20rebuilt_5arcmega_5arcgen_lr8e6_cos_wd005_pairs7_fast_from_step7000_hf"
RUN_ID=nvarc_qwen3_4b_resume93k_to150k_lr4e6_constant_20260814
RUN_ROOT="$BASE/runs/$RUN_ID"
CHECKPOINT_DIR="$RUN_ROOT/checkpoints"
SOURCE_CHECKPOINT="$SOURCE_RUN/checkpoints/step_93000"
BASE_CONFIG="$SOURCE_RUN/config_fast_from_step7000_hf.yaml"
MODEL_EXPORT="$BASE/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf"
PYTHON_BIN="$BASE/NeMo-RL/.venv/bin/python"
TRAIN_SCRIPT="$BASE/datarepo/scripts/run_nvarc_nemo_sft_rebuilt.py"

mkdir -p "$RUN_ROOT/logs" "$CHECKPOINT_DIR"
if [[ ! -d "$CHECKPOINT_DIR/step_93000" ]]; then
  cp -al "$SOURCE_CHECKPOINT" "$CHECKPOINT_DIR/step_93000"
fi

export PATH="/home/ubuntu/.local/bin:$PATH"
if [[ -f "$BASE/secrets.env" ]]; then
  set -a
  source "$BASE/secrets.env"
  set +a
fi
export HF_HOME="$BASE/hf_cache"
export HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
export HF_HUB_CACHE="$BASE/hf_cache/hub"
export UV_CACHE_DIR="$BASE/uv_cache"
export UV_LINK_MODE=copy
export TMPDIR=/tmp/qwen4b_resume93k_lr4e6/tmp
export RAY_TMPDIR=/tmp/qwen4b_resume93k_lr4e6/ray
export TRITON_CACHE_DIR=/tmp/qwen4b_resume93k_lr4e6/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/qwen4b_resume93k_lr4e6/torchinductor
export NRL_MEGATRON_CHECKPOINT_DIR="$BASE/megatron_checkpoints"
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
export PYTHONPATH="$BASE/datarepo${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_RESUME=never
unset WANDB_RUN_ID
mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

OVERRIDES=(
  "sft.max_num_steps=150000"
  "checkpointing.checkpoint_dir=$CHECKPOINT_DIR"
  "policy.model_name=$MODEL_EXPORT"
  "policy.tokenizer.name=$MODEL_EXPORT"
  "policy.megatron_cfg.optimizer.lr=4e-6"
  "policy.megatron_cfg.optimizer.min_lr=4e-6"
  "policy.megatron_cfg.scheduler.lr_decay_style=constant"
  "policy.megatron_cfg.scheduler.lr_decay_iters=150000"
  "policy.megatron_cfg.scheduler.lr_warmup_init=4e-6"
  "policy.megatron_cfg.scheduler.lr_warmup_iters=0"
  "policy.megatron_cfg.scheduler.override_opt_param_scheduler=true"
  "policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=false"
  "logger.log_dir=$RUN_ROOT/logs"
  "logger.wandb.name=$RUN_ID"
)

cd "$BASE/NeMo-RL"
if [[ "${1:-}" == "--check-data" ]]; then
  exec "$PYTHON_BIN" -u "$TRAIN_SCRIPT" \
    --config "$BASE_CONFIG" \
    --check-data \
    --check-train-rows 16 \
    --check-val-rows 16 \
    --check-output-json "$RUN_ROOT/preflight_data.json" \
    "${OVERRIDES[@]}"
fi

exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
echo "[$(date -Is)] resuming Qwen3-4B from step 93000 to 150000 at constant lr=4e-6"
echo "source_checkpoint=$SOURCE_CHECKPOINT"
echo "checkpoint_dir=$CHECKPOINT_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader
exec "$PYTHON_BIN" -u "$TRAIN_SCRIPT" --config "$BASE_CONFIG" "${OVERRIDES[@]}"
