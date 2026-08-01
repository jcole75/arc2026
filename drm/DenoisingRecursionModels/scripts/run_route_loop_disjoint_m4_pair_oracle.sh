#!/usr/bin/env bash
set -euo pipefail

# Diagnostic only: evaluate all six fixed top-2 expert coalitions using the
# completed disjoint M4 checkpoints. This tests the expert bank independently
# of the learned dynamic selector.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
REPLICATION_ROOT="${DRM_REPLICATION_ROOT:-$ROOT_DIR/results/route_loop_disjoint_replication_muon002_20260727}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_next_support_w512_c2_route_loop_eval}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
SEEDS="${DRM_SEEDS:-1 2}"
PAIRS="${DRM_EXPERT_PAIRS:-01 02 03 12 13 23}"

cd "$ROOT_DIR"

for seed in $SEEDS; do
  checkpoint="$REPLICATION_ROOT/seed_$seed/m4_mole/step_1000"
  [[ -s "$checkpoint" ]] || {
    echo "missing M4 checkpoint: $checkpoint" >&2
    exit 1
  }
  for pair in $PAIRS; do
    first="${pair:0:1}"
    second="${pair:1:1}"
    eval_root="$REPLICATION_ROOT/seed_$seed/m4_pair_oracle/pair_$pair"
    metrics="$eval_root/step_1000/metrics.json"
    [[ -s "$metrics" ]] && continue
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$checkpoint" \
      --output-dir "$eval_root" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
      "arch.route_loop_routing_mode=learned" \
      "arch.route_loop_iter_norm=true" \
      "arch.route_loop_forced_experts=[$first,$second]"
  done
done

echo "RouteLoop M4 fixed-pair oracle complete: $REPLICATION_ROOT"
