#!/usr/bin/env bash
set -euo pipefail

# Preregistered width-512 MoLE-DRM mechanics/signal screen (M0-M4).
# All arms start from the same dense checkpoint and receive the same examples.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_OUTPUT_ROOT:-$ROOT_DIR/results/route_loop_q0_muon002_20260727}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w512_c2_route_loop_eval}"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-1000}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-88}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
OPTIMIZER="${DRM_OPTIMIZER:-muon}"
BASE_LR="${DRM_LR:-0.0001}"
MUON_LR="${DRM_MUON_LR:-0.002}"
MUON_MOMENTUM="${DRM_MUON_MOMENTUM:-0.95}"

[[ -s "$SOURCE_CHECKPOINT" ]] || {
  echo "missing dense source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
}
[[ -d "$DATA_PATH" ]] || {
  echo "missing Q0 dataset: $DATA_PATH" >&2
  exit 1
}

mkdir -p "$OUTPUT_ROOT"
cd "$ROOT_DIR"

cat >"$OUTPUT_ROOT/protocol.txt" <<EOF
source_checkpoint=$SOURCE_CHECKPOINT
data_path=$DATA_PATH
config_name=$CONFIG_NAME
train_steps=$TRAIN_STEPS
train_batch=$TRAIN_BATCH
eval_batch=$EVAL_BATCH
optimizer=$OPTIMIZER
base_lr=$BASE_LR
muon_lr=$MUON_LR
muon_momentum=$MUON_MOMENTUM
seed=0
EOF

arm_overrides() {
  case "$1" in
    m0_dense)
      echo "arch.route_loop_num_experts=0"
      ;;
    m1_fixed)
      echo "arch.route_loop_routing_mode=fixed arch.route_loop_iter_norm=false"
      ;;
    m2_cyclic)
      echo "arch.route_loop_routing_mode=cyclic arch.route_loop_iter_norm=false"
      ;;
    m3_routeloop)
      echo "arch.route_loop_routing_mode=learned arch.route_loop_iter_norm=false"
      ;;
    m4_mole)
      echo "arch.route_loop_routing_mode=learned arch.route_loop_iter_norm=true"
      ;;
    *)
      echo "unknown Q0 arm: $1" >&2
      return 1
      ;;
  esac
}

for arm in m0_dense m1_fixed m2_cyclic m3_routeloop m4_mole; do
  read -r -a overrides <<<"$(arm_overrides "$arm")"
  arm_root="$OUTPUT_ROOT/$arm"
  if [[ ! -s "$arm_root/step_$TRAIN_STEPS" ]]; then
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$arm_root" \
      --adapt-epochs 2000 \
      --max-steps "$TRAIN_STEPS" \
      --checkpoint-every 250 \
      --ema-snapshot-steps 250 500 1000 \
      --resume \
      --wandb-mode disabled \
      "global_batch_size=$TRAIN_BATCH" \
      "optimizer=$OPTIMIZER" \
      "lr=$BASE_LR" \
      "muon_lr=$MUON_LR" \
      "muon_momentum=$MUON_MOMENTUM" \
      "lr_warmup_steps=0" \
      "lr_min_ratio=1.0" \
      "save_optimizer_state=false" \
      "seed=0" \
      "${overrides[@]}"
  fi

  for step in 250 500 1000; do
    checkpoint="$arm_root/step_$step"
    eval_root="$arm_root/eval_step_$step"
    [[ -s "$checkpoint" ]] || continue
    [[ -s "$eval_root/step_$step/metrics.json" ]] && continue
    eval_overrides=()
    if [[ "$step" -eq "$TRAIN_STEPS" ]]; then
      eval_overrides+=(
        "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]"
      )
    fi
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$checkpoint" \
      --output-dir "$eval_root" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "${eval_overrides[@]}" \
      "${overrides[@]}"
  done
done

echo "RouteLoop Q0 complete: $OUTPUT_ROOT"
