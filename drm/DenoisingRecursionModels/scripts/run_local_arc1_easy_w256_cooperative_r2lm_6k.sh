#!/usr/bin/env bash
set -euo pipefail

# Fast cooperative R²LM proxy:
# zero-step initialization -> 6k full-weight ARC1-easy training -> matched
# AIRV-8 learned/random/fixed-pair diagnostics plus learned AIRV-32.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_6k_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$CHECKPOINT_ROOT/sources}"
SOURCE_CHECKPOINT="$SOURCE_ROOT/cooperative/step_0"
ADAPT_DIR="${DRM_ADAPT_DIR:-$CHECKPOINT_ROOT/adapted/cooperative}"
TRAIN_DATA="${DRM_TRAIN_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
AIRV8_DATA="${DRM_AIRV8_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w256_cooperative_r2lm_eval}"
TRAINING_STRATEGY="${DRM_ROUTED_TRAINING_STRATEGY:-learned}"
RESUME_FROM="${DRM_RESUME_FROM:-}"
TOURNAMENT_INTERVAL="${DRM_TOURNAMENT_INTERVAL:-32}"
TOURNAMENT_BATCH="${DRM_TOURNAMENT_BATCH_SIZE:-2}"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-6000}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-144}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-512}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-cooperative-r2lm-w256-c4-arc1easy-6k}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-coopr2lmw256arc1easy6k20260721b}"
FINAL_CHECKPOINT="$ADAPT_DIR/step_$TRAIN_STEPS"

case "$TRAINING_STRATEGY" in
  learned|random|balanced_learned|capacity_learned|group_capacity_learned) ;;
  *)
    echo "unsupported routed training strategy: $TRAINING_STRATEGY" >&2
    exit 2
    ;;
esac

mkdir -p "$GROUP_ROOT/.locks" "$CHECKPOINT_ROOT"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[cooperative-r2lm] another worker owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

[[ -x "$PYTHON_BIN" ]] || { echo "missing Python: $PYTHON_BIN" >&2; exit 1; }
for path in "$TRAIN_DATA" "$AIRV8_DATA"; do
  [[ -s "$path/train/dataset.json" && -s "$path/test/dataset.json" ]] || {
    echo "incomplete dataset: $path" >&2
    exit 1
  }
done

validate_source() {
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_ROOT/initialization_manifest.json" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$TRAIN_DATA" <<'PY'
from pathlib import Path
import sys
import torch

checkpoint, data_path = map(Path, sys.argv[1:])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
config, arch = payload["config"], payload["config"]["arch"]
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(arch["hidden_size"]) == 256 and int(arch["L_cycles"]) == 4
assert int(arch["routed_num_experts"]) == 4
assert arch["routed_execution_mode"] == "top2_adapters"
assert arch["routed_step_routing"] is True
assert arch["routed_expert_weight_sharing"] is True
assert int(arch["routed_adapter_rank"]) == 64
assert arch["token_weight_sharing"] == "input_label_output"
assert config["support_context"] is True
assert Path(config["data_paths"][0]) == data_path
PY
}

validate_adaptation() {
  [[ -s "$FINAL_CHECKPOINT" && -s "$ADAPT_DIR/step_3000" && -s "$ADAPT_DIR/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE_CHECKPOINT" "$TRAIN_STEPS" "$TRAIN_BATCH" \
    "$TRAINING_STRATEGY" "$TOURNAMENT_INTERVAL" "$TOURNAMENT_BATCH" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
source, steps, batch, training_strategy, tournament_interval, tournament_batch = (
    sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
    int(sys.argv[6]), int(sys.argv[7])
)
adaptation = report["adaptation"]
config, arch = adaptation["config"], adaptation["config"]["arch"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(adaptation["optimizer_steps"]) == steps
assert int(adaptation["global_batch_size"]) == batch
assert arch["routed_execution_mode"] == "top2_adapters"
assert arch["routed_step_routing"] is True
assert arch["routed_training_strategy"] == training_strategy
assert int(config["routed_tournament_interval"]) == tournament_interval
assert int(config["routed_tournament_batch_size"]) == tournament_batch
# A resumed report lists snapshots produced by the continuation process only.
# The shell precondition above independently validates the persisted step-3000
# EMA artifact, so requiring it to be duplicated in this report is incorrect.
assert report["wandb"]["mode"] == "online"
PY
}

metrics_path() {
  local root="$1" step="$2"
  printf '%s/step_%s/metrics.json\n' "$root" "$step"
}

validate_metrics() {
  local root="$1" step="$2" metrics diagnostics
  metrics="$(metrics_path "$root" "$step")"
  diagnostics="$(dirname "$metrics")/evaluators/ARC/candidate_diagnostics.json"
  [[ -s "$metrics" && -s "$diagnostics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$diagnostics" "$ADAPT_DIR/step_$step" <<'PY'
import json, math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
diagnostics = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[3]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
assert len(diagnostics["queries"]) == 24
PY
}

write_protocol() {
  "$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$TRAIN_DATA" "$AIRV8_DATA" \
    "$TRAIN_BATCH" "$EVAL_BATCH" "$WANDB_PROJECT" "$WANDB_RUN_NAME" "$WANDB_RUN_ID" \
    "$TRAINING_STRATEGY" "$TOURNAMENT_INTERVAL" "$TOURNAMENT_BATCH" <<'PY'
import json, os
from pathlib import Path
import sys

output, source, train_data, airv8_data = map(Path, sys.argv[1:5])
train_batch, eval_batch = map(int, sys.argv[5:7])
project, run_name, run_id, training_strategy = sys.argv[7:11]
tournament_interval, tournament_batch = map(int, sys.argv[11:13])
payload = {
    "format_version": 1,
    "group_id": output.parent.name,
    "hypothesis": "state-conditioned cooperative expert pairs improve one shared denoising trajectory",
    "model": {
        "architecture": "cooperative step-routed R2LM",
        "width": 256,
        "parameters": 1981564,
        "trained_recurrences": 4,
        "stored_full_blocks": 2,
        "active_full_blocks": 2,
        "expert_adapters": 4,
        "pair_routes": ["L0+L1", "L0+L2", "L0+L3", "L1+L2", "L1+L3", "L2+L3"],
        "router_granularity": "example x recurrent-block-call",
        "calls_per_forward": 15,
        "adapter_rank": 64,
        "token_weight_sharing": "input_label_output",
        "training_route_policy": training_strategy,
    },
    "source": {"checkpoint": str(source), "seed": 42, "optimizer_steps": 0},
    "training": {
        "dataset": str(train_data), "optimizer_steps": 6000,
        "batch_size": train_batch, "ema": 0.999,
        "bootstrap_optimizer_steps": 500,
        "tournament_interval": tournament_interval,
        "tournament_probe_batch": tournament_batch,
        "intermediate_loss_weight": 0.1,
        "route_execution": {
            "random": "uniform random for all optimizer steps",
            "capacity_learned": "500-step random bootstrap, then exact-capacity learned assignment",
            "group_capacity_learned": "500-step random bootstrap, then puzzle-coherent group-capacity learned assignment",
        }.get(training_strategy, "500-step random bootstrap, then learned routing with exploration"),
        "batch_probe": {
            "batch_128_examples_per_second": 115.87,
            "batch_144_examples_per_second": 116.81,
            "batch_144_peak_reserved_gib": 21.38,
            "batch_160": "OOM",
        },
    },
    "evaluation": {
        "airv8_dataset": str(airv8_data), "parent_tasks": 24,
        "views_per_parent": 8, "batch_size": eval_batch,
        "policies": ["learned step router", "balanced random step router", "six fixed pairs"],
        "additional": "learned router AIRV32 on the complete dataset",
    },
    "wandb": {"mode": "online", "project": project, "run_name": run_name, "run_id": run_id},
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY
}

run_eval() {
  local label="$1" step="$2" data="$3"
  shift 3
  local output="$GROUP_ROOT/ema_step_$step/$label"
  if validate_metrics "$output" "$step"; then
    echo "[cooperative-r2lm] eval already complete step=$step policy=$label"
    return
  fi
  echo "[cooperative-r2lm] $(date -Is) eval step=$step policy=$label"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$ADAPT_DIR/step_$step" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$data]" "data_paths_test=[$data]" "$@"
  validate_metrics "$output" "$step"
}

log_eval() {
  local label="$1"
  local step="$2"
  local log_step="$3"
  local root="$GROUP_ROOT/ema_step_$step/$label"
  local marker="$root/.wandb_logged"
  [[ -e "$marker" ]] && return
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$(metrics_path "$root" "$step")" \
    --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
    --checkpoint-step "$step" --log-step "$log_step" --metric-prefix "${label}_step${step}"
  touch "$marker"
}

echo "[cooperative-r2lm] $(date -Is) group=$GROUP_ID train=${TRAIN_STEPS}x${TRAIN_BATCH} strategy=$TRAINING_STRATEGY tournament=${TOURNAMENT_BATCH}/${TOURNAMENT_INTERVAL} eval_batch=$EVAL_BATCH"
echo "[cooperative-r2lm] wandb=online project=$WANDB_PROJECT id=$WANDB_RUN_ID"

if ! validate_source; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "invalid existing source tree: $SOURCE_ROOT" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" initialize_untrained_support_variants.py \
      --data-path "$TRAIN_DATA" --output-root "$SOURCE_ROOT" \
      --variant "cooperative=$CONFIG_NAME" --seed 42 --global-batch-size 32
  validate_source
fi
write_protocol

if validate_adaptation; then
  echo "[cooperative-r2lm] reusing validated training artifacts"
else
  if [[ -s "$FINAL_CHECKPOINT" || -s "$ADAPT_DIR/finetune_report.json" ]]; then
    echo "invalid completed adaptation artifacts: $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  echo "[cooperative-r2lm] $(date -Is) starting/resuming training"
  resume_args=(--resume)
  if [[ -n "$RESUME_FROM" ]]; then
    [[ -s "$RESUME_FROM" ]] || { echo "missing resume checkpoint: $RESUME_FROM" >&2; exit 1; }
    resume_args=(--resume-from "$RESUME_FROM")
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$ADAPT_DIR" \
      --adapt-epochs 12000 --max-steps "$TRAIN_STEPS" --log-every 50 \
      --checkpoint-every 500 --recovery-keep 2 --ema-snapshot-every 3000 \
      "${resume_args[@]}" --wandb-mode online --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
      "global_batch_size=$TRAIN_BATCH" \
      "arch.routed_training_strategy=$TRAINING_STRATEGY" \
      "routed_tournament_interval=$TOURNAMENT_INTERVAL" \
      "routed_tournament_batch_size=$TOURNAMENT_BATCH"
  validate_adaptation
fi

# Midpoint signal, then the complete final policy comparison.
run_eval learned 3000 "$AIRV8_DATA"
log_eval learned 3000 6001

run_eval learned 6000 "$AIRV8_DATA"
run_eval random 6000 "$AIRV8_DATA" "arch.routed_inference_strategy=random"
for route in 0 1 2 3 4 5; do
  run_eval "fixed_route_$route" 6000 "$AIRV8_DATA" "+arch.routed_forced_expert=$route"
done

log_eval learned 6000 6002
log_eval random 6000 6003
for route in 0 1 2 3 4 5; do
  log_eval "fixed_route_$route" 6000 "$((6004 + route))"
done

summary_root="$GROUP_ROOT/ema_step_6000"
"$PYTHON_BIN" scripts/summarize_cooperative_r2lm.py \
  --root "$summary_root" --step 6000 --views 8 --batch-size "$EVAL_BATCH"

run_eval learned_airv32 6000 "$TRAIN_DATA"

"$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
  --metrics "$(metrics_path "$GROUP_ROOT/ema_step_6000/learned_airv32" 6000)" \
  --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
  --checkpoint-step 6000 --log-step 6011 --metric-prefix final_learned_airv32 --mark-complete

touch "$GROUP_ROOT/done"
echo "[cooperative-r2lm] $(date -Is) complete summary=$summary_root/summary.json"
