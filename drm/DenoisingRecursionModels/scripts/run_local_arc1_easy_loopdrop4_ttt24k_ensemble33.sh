#!/usr/bin/env bash
set -euo pipefail

# Compute-matched loop-drop experiment:
#   prior R2LM: anchor + 1 expert, batch 80
#   this run:    anchor + 3 experts, batch 40
# Four deterministic leave-one-out masks receive 9/8/8/8 disjoint AIRV views
# so the voted ensemble uses exactly the baseline's 33 total candidates/task.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_loopdrop4_ttt24k_ensemble33_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$CHECKPOINT_ROOT/sources}"
SOURCE_CHECKPOINT="$SOURCE_ROOT/loopdrop4/step_0"
ADAPT_DIR="${DRM_ADAPT_DIR:-$CHECKPOINT_ROOT/adapted/loopdrop4}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
PARTITION_ROOT="${DRM_PARTITION_ROOT:-$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4}"
CONFIG_NAME="cfg_local_arc1_easy_support_loopdrop4_eval"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-24000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-40}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-256}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-loopdrop4-w512-c4-tiedtokens-arc1easy-ttt24k-ensemble33}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-loopdrop4arc1easy24k20260721}"
BASELINE_METRICS="${DRM_BASELINE_METRICS:-$ROOT_DIR/results/local_arc1_easy_r2lm_full_forced_experts_airv32_20260721/learned_router_rng_aligned/step_24000/metrics.json}"
FINAL_CHECKPOINT="$ADAPT_DIR/step_$TTT_STEPS"

mkdir -p "$GROUP_ROOT" "$CHECKPOINT_ROOT" "$GROUP_ROOT/.locks"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[loopdrop4] another worker already owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[loopdrop4] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[loopdrop4] dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi

validate_source() {
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_ROOT/initialization_manifest.json" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$DATA_PATH" <<'PY'
import sys
from pathlib import Path
import torch

checkpoint, data_path = map(Path, sys.argv[1:])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
config, arch = payload["config"], payload["config"]["arch"]
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(arch["hidden_size"]) == 512 and int(arch["L_cycles"]) == 4
assert int(arch["L_layers"]) == 4 and int(arch["routed_num_experts"]) == 4
assert arch["routed_execution_mode"] == "leave_one_out"
assert arch["routed_training_strategy"] == "random"
assert arch["routed_route_granularity"] == "batch"
assert arch["routed_expert_weight_sharing"] is False
assert arch["token_weight_sharing"] == "input_label_output"
assert config["support_context"] is True
assert Path(config["data_paths"][0]) == data_path
PY
}

validate_adaptation() {
  [[ -s "$FINAL_CHECKPOINT" && -s "$ADAPT_DIR/step_12000" && -s "$ADAPT_DIR/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE_CHECKPOINT" "$TTT_STEPS" "$TTT_BATCH_SIZE" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
source = sys.argv[2]
steps, batch = map(int, sys.argv[3:])
adaptation = report["adaptation"]
config, arch = adaptation["config"], adaptation["config"]["arch"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(adaptation["optimizer_steps"]) == steps
assert int(adaptation["global_batch_size"]) == batch
assert int(arch["routed_num_experts"]) == 4
assert arch["routed_execution_mode"] == "leave_one_out"
assert arch["token_weight_sharing"] == "input_label_output"
assert int(config["routed_tournament_interval"]) == 0
assert any(int(item["optimizer_step"]) == 12000 for item in adaptation["snapshots"])
assert report["wandb"]["mode"] == "online"
PY
}

fold_metrics_path() {
  local step="$1" fold="$2"
  printf '%s/ema_step_%s/folds/fold_%s/step_%s/metrics.json\n' "$GROUP_ROOT" "$step" "$fold" "$step"
}

validate_fold_metrics() {
  local step="$1" fold="$2" metrics diagnostics
  metrics="$(fold_metrics_path "$step" "$fold")"
  diagnostics="$(dirname "$metrics")/evaluators/ARC/candidate_diagnostics.json"
  [[ -s "$metrics" && -s "$diagnostics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$diagnostics" "$ADAPT_DIR/step_$step" <<'PY'
import json, math, sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
diagnostics = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[3]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
assert len(diagnostics["queries"]) == 24
PY
}

write_protocol() {
  "$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" "$PARTITION_ROOT" \
    "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" "$WANDB_PROJECT" "$WANDB_RUN_NAME" "$WANDB_RUN_ID" <<'PY'
import json, os, sys
from pathlib import Path

output, source, data, partitions = map(Path, sys.argv[1:5])
train_batch, eval_batch = map(int, sys.argv[5:7])
project, run_name, run_id = sys.argv[7:10]
payload = {
    "format_version": 1,
    "group_id": output.parent.name,
    "hypothesis": "balanced drop-one loop subnetworks produce complementary ARC candidates without a learned router",
    "comparison": {
        "prior_active_depth": 2,
        "prior_train_batch": 80,
        "loopdrop_active_depth": 4,
        "loopdrop_train_batch": train_batch,
        "compute_match": "active_depth_x_batch is 160 for both runs",
    },
    "model": {
        "architecture": "four-fold leave-one-loop-out R2LM",
        "width": 512,
        "trained_recurrences": 4,
        "stored_blocks": 5,
        "active_blocks": 4,
        "optional_loop_layers": 4,
        "mask_schedule": "optimizer_step_mod_4",
        "token_weight_sharing": "input_label_output",
    },
    "source": {"checkpoint": str(source), "seed": 42, "optimizer_steps": 0},
    "training": {"optimizer_steps": 24000, "batch_size": train_batch, "ema": 0.999},
    "evaluation": {
        "dataset": str(data),
        "partition_root": str(partitions),
        "parent_tasks": 24,
        "views_per_fold": [9, 8, 8, 8],
        "total_views_per_parent": 33,
        "batch_size": eval_batch,
        "aggregation": "sum votes then mean confidence",
    },
    "wandb": {"mode": "online", "project": project, "run_name": run_name, "run_id": run_id},
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY
}

echo "[loopdrop4] $(date -Is) group=$GROUP_ID"
echo "[loopdrop4] train=${TTT_STEPS}x${TTT_BATCH_SIZE} active_depth=4 ensemble_views=9+8+8+8 batch=$EVAL_BATCH_SIZE"
echo "[loopdrop4] wandb=online project=$WANDB_PROJECT name=$WANDB_RUN_NAME id=$WANDB_RUN_ID"

"$PYTHON_BIN" scripts/build_loopdrop_eval_partitions.py \
  --source "$DATA_PATH" --output-root "$PARTITION_ROOT" --folds 4

if ! validate_source; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[loopdrop4] invalid existing source tree: $SOURCE_ROOT" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" initialize_untrained_support_variants.py \
      --data-path "$DATA_PATH" --output-root "$SOURCE_ROOT" \
      --variant "loopdrop4=$CONFIG_NAME" --seed 42 --global-batch-size 32
  validate_source
fi
write_protocol

if validate_adaptation; then
  echo "[loopdrop4] reusing validated training artifacts"
else
  if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$FINAL_CHECKPOINT" ]]; then
    echo "[loopdrop4] invalid completed adaptation artifacts in $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  echo "[loopdrop4] $(date -Is) starting/resuming training"
  env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" --output-dir "$ADAPT_DIR" \
      --adapt-epochs 24000 --max-steps "$TTT_STEPS" --log-every 100 \
      --checkpoint-every 1000 --recovery-keep 2 --ema-snapshot-every 12000 \
      --resume --wandb-mode online --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation
fi

for step in 12000 24000; do
  checkpoint="$ADAPT_DIR/step_$step"
  fold_root="$GROUP_ROOT/ema_step_$step/folds"
  for fold in 0 1 2 3; do
    output_dir="$fold_root/fold_$fold"
    metrics="$(fold_metrics_path "$step" "$fold")"
    if ! validate_fold_metrics "$step" "$fold"; then
      echo "[loopdrop4] $(date -Is) evaluating step=$step omit=$fold"
      mkdir -p "$output_dir"
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
        "$PYTHON_BIN" evaluate_checkpoint.py \
          --config-name "$CONFIG_NAME" --checkpoint "$checkpoint" \
          --output-dir "$output_dir" "global_batch_size=$EVAL_BATCH_SIZE" \
          "+arch.routed_forced_expert=$fold" \
          "data_paths=[$PARTITION_ROOT/fold_$fold]" \
          "data_paths_test=[$PARTITION_ROOT/fold_$fold]"
      validate_fold_metrics "$step" "$fold"
    fi
    marker="$output_dir/.wandb_logged"
    if [[ ! -e "$marker" ]]; then
      "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
        --metrics "$metrics" --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" \
        --run-name "$WANDB_RUN_NAME" --checkpoint-step "$step" \
        --log-step "$((24001 + (step / 12000 - 1) * 5 + fold))" \
        --metric-prefix "eval_step${step}_omit${fold}"
      touch "$marker"
    fi
  done

  ensemble_dir="$GROUP_ROOT/ema_step_$step/ensemble"
  baseline_args=()
  if [[ "$step" == "24000" && -s "$BASELINE_METRICS" ]]; then
    baseline_args+=(--baseline-metrics "$BASELINE_METRICS")
  fi
  "$PYTHON_BIN" scripts/summarize_loopdrop_ensemble.py \
    --fold-root "$fold_root" --output-dir "$ensemble_dir" \
    --checkpoint "$checkpoint" --step "$step" \
    --partition-manifest "$PARTITION_ROOT/partition_manifest.json" \
    "${baseline_args[@]}"
  ensemble_marker="$ensemble_dir/.wandb_logged"
  if [[ ! -e "$ensemble_marker" ]]; then
    complete_args=()
    if [[ "$step" == "24000" ]]; then complete_args+=(--mark-complete); fi
    "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
      --metrics "$ensemble_dir/metrics.json" --project "$WANDB_PROJECT" \
      --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
      --checkpoint-step "$step" --log-step "$((24005 + (step / 12000 - 1) * 5))" \
      --metric-prefix "eval_step${step}_ensemble33" "${complete_args[@]}"
    touch "$ensemble_marker"
  fi
done

touch "$GROUP_ROOT/done"
echo "[loopdrop4] $(date -Is) complete summary=$GROUP_ROOT/ema_step_24000/ensemble/summary.json"
