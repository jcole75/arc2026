#!/usr/bin/env bash
set -euo pipefail

# Bounded post-Q0 replication: task-fixed, learned, and full MoLE on two new
# seeds and the existing disjoint 24-task ARC-1 confirmation suite.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
REFERENCE_DATA="${DRM_REFERENCE_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
OUTPUT_ROOT="${DRM_OUTPUT_ROOT:-$ROOT_DIR/results/route_loop_disjoint_replication_muon002_20260727}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_next_support_w512_c2_route_loop_eval}"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-1000}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-88}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
OPTIMIZER="${DRM_OPTIMIZER:-muon}"
BASE_LR="${DRM_LR:-0.0001}"
MUON_LR="${DRM_MUON_LR:-0.002}"
MUON_MOMENTUM="${DRM_MUON_MOMENTUM:-0.95}"
SEEDS="${DRM_SEEDS:-1 2}"
ARMS="${DRM_ARMS:-m1_fixed m3_routeloop m4_mole}"

[[ -s "$SOURCE_CHECKPOINT" ]] || {
  echo "missing dense source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
}

"$PYTHON_BIN" - "$REFERENCE_DATA" "$DATA_PATH" <<'PY'
import json
from pathlib import Path
import sys

reference_path, replication_path = map(Path, sys.argv[1:])
reference = json.loads(
    (reference_path / "easy_suite_manifest.json").read_text(encoding="utf-8")
)
replication = json.loads(
    (replication_path / "easy_suite_manifest.json").read_text(encoding="utf-8")
)
reference_ids = set(reference["selected_task_ids"])
replication_ids = set(replication["selected_task_ids"])
assert len(reference_ids) == 24
assert len(replication_ids) == 24
assert not reference_ids.intersection(replication_ids)
assert int(replication["num_aug"]) == 32
assert int(replication["query_outputs"]) == 24
print(
    "[replication] validated disjoint suite:"
    f" reference={len(reference_ids)} replication={len(replication_ids)}"
    " overlap=0 aug=32"
)
PY

mkdir -p "$OUTPUT_ROOT"
cd "$ROOT_DIR"

cat >"$OUTPUT_ROOT/protocol.txt" <<EOF
source_checkpoint=$SOURCE_CHECKPOINT
reference_data=$REFERENCE_DATA
data_path=$DATA_PATH
config_name=$CONFIG_NAME
train_steps=$TRAIN_STEPS
train_batch=$TRAIN_BATCH
eval_batch=$EVAL_BATCH
optimizer=$OPTIMIZER
base_lr=$BASE_LR
muon_lr=$MUON_LR
muon_momentum=$MUON_MOMENTUM
seeds=$SEEDS
arms=$ARMS
EOF

arm_overrides() {
  case "$1" in
    m1_fixed)
      echo "arch.route_loop_routing_mode=fixed arch.route_loop_iter_norm=false"
      ;;
    m3_routeloop)
      echo "arch.route_loop_routing_mode=learned arch.route_loop_iter_norm=false"
      ;;
    m4_mole)
      echo "arch.route_loop_routing_mode=learned arch.route_loop_iter_norm=true"
      ;;
    *)
      echo "unknown replication arm: $1" >&2
      return 1
      ;;
  esac
}

for seed in $SEEDS; do
  for arm in $ARMS; do
    read -r -a overrides <<<"$(arm_overrides "$arm")"
    arm_root="$OUTPUT_ROOT/seed_$seed/$arm"
    checkpoint="$arm_root/step_$TRAIN_STEPS"
    if [[ ! -s "$checkpoint" ]]; then
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$CONFIG_NAME" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$DATA_PATH" \
        --output-dir "$arm_root" \
        --adapt-epochs 2000 \
        --max-steps "$TRAIN_STEPS" \
        --checkpoint-every 250 \
        --ema-snapshot-steps "$TRAIN_STEPS" \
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
        "seed=$seed" \
        "${overrides[@]}"
    fi

    eval_root="$arm_root/eval_step_$TRAIN_STEPS"
    if [[ ! -s "$eval_root/step_$TRAIN_STEPS/metrics.json" ]]; then
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$CONFIG_NAME" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_root" \
        "global_batch_size=$EVAL_BATCH" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]" \
        "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
        "seed=$seed" \
        "${overrides[@]}"
    fi
  done
done

echo "RouteLoop disjoint replication complete: $OUTPUT_ROOT"
