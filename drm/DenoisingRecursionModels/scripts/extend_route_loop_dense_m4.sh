#!/usr/bin/env bash
set -euo pipefail

# Exact continuation of the matched dense-vs-M4 Q0 trajectories. Recovery
# checkpoints contain optimizer, EMA, model, and CPU/CUDA RNG state.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_OUTPUT_ROOT:-$ROOT_DIR/results/route_loop_q0_muon002_20260727}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w512_c2_route_loop_eval}"
TARGET_STEPS="${DRM_TARGET_STEPS:-2000}"
SNAPSHOT_STEPS="${DRM_EMA_SNAPSHOT_STEPS:-$TARGET_STEPS}"
ADAPT_EPOCHS="${DRM_ADAPT_EPOCHS:-15000}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-88}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"

[[ -s "$SOURCE_CHECKPOINT" ]] || {
  echo "missing dense source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
}

cd "$ROOT_DIR"
read -r -a snapshot_steps <<<"$SNAPSHOT_STEPS"
for step in "${snapshot_steps[@]}"; do
  [[ "$step" =~ ^[0-9]+$ && "$step" -le "$TARGET_STEPS" ]] || {
    echo "invalid EMA snapshot step for target $TARGET_STEPS: $step" >&2
    exit 1
  }
done

arm_overrides() {
  case "$1" in
    m0_dense)
      echo "arch.route_loop_num_experts=0"
      ;;
    m4_mole)
      echo "arch.route_loop_routing_mode=learned arch.route_loop_iter_norm=true"
      ;;
    *)
      echo "unknown extension arm: $1" >&2
      return 1
      ;;
  esac
}

for arm in m0_dense m4_mole; do
  read -r -a overrides <<<"$(arm_overrides "$arm")"
  arm_root="$OUTPUT_ROOT/$arm"
  recovery="$(
    find "$arm_root" -maxdepth 1 -type f \
      -name 'training_state_step_*.pt' -print | sort -V | tail -n 1
  )"
  [[ -s "$recovery" ]] || {
    echo "missing exact recovery checkpoint under: $arm_root" >&2
    exit 1
  }

  checkpoint="$arm_root/step_$TARGET_STEPS"
  if [[ ! -s "$checkpoint" ]]; then
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$arm_root" \
      --adapt-epochs "$ADAPT_EPOCHS" \
      --max-steps "$TARGET_STEPS" \
      --checkpoint-every 500 \
      --ema-snapshot-steps "${snapshot_steps[@]}" \
      --resume \
      --wandb-mode disabled \
      "global_batch_size=$TRAIN_BATCH" \
      "optimizer=muon" \
      "lr=0.0001" \
      "muon_lr=0.002" \
      "muon_momentum=0.95" \
      "lr_warmup_steps=0" \
      "lr_min_ratio=1.0" \
      "save_optimizer_state=false" \
      "seed=0" \
      "${overrides[@]}"
  fi

  for step in "${snapshot_steps[@]}"; do
    checkpoint="$arm_root/step_$step"
    eval_root="$arm_root/eval_step_$step"
    [[ -s "$checkpoint" ]] || {
      echo "missing requested EMA snapshot: $checkpoint" >&2
      exit 1
    }
    [[ -s "$eval_root/step_$step/metrics.json" ]] && continue
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$checkpoint" \
      --output-dir "$eval_root" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
      "${overrides[@]}"
  done
done

echo "RouteLoop dense-vs-M4 extension complete: target=$TARGET_STEPS"
