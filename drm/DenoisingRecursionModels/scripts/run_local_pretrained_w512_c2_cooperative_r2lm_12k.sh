#!/usr/bin/env bash
set -euo pipefail

# Scale the hard-balanced cooperative router only after the width-256 mechanics
# screen.  The dense pretrained two-layer block is converted losslessly to an
# anchor + shared expert; zero adapters preserve the source function.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_pretrained_w512_c2_cooperative_r2lm_12k_20260722}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
ADAPT_DIR="$CHECKPOINT_ROOT/adapted/cooperative"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w512_c2_cooperative_r2lm_balanced_learned_eval}"
TRAINING_STRATEGY="${DRM_ROUTED_TRAINING_STRATEGY:-balanced_learned}"
TOURNAMENT_INTERVAL="${DRM_TOURNAMENT_INTERVAL:-64}"
TOURNAMENT_BATCH="${DRM_TOURNAMENT_BATCH_SIZE:-8}"
TOURNAMENT_TARGET_MODE="${DRM_TOURNAMENT_TARGET_MODE:-softmax}"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-12000}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-64}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-1024}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-pretrained-w512-c2-cooperative-r2lm-hard-balanced-12k}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-prew512c2coopr2lm12k20260722}"
FINAL_CHECKPOINT="$ADAPT_DIR/step_$TRAIN_STEPS"

mkdir -p "$GROUP_ROOT/.locks" "$CHECKPOINT_ROOT"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[pretrained-cooperative] another worker owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_source() {
  local source_config
  source_config="$(dirname "$SOURCE_CHECKPOINT")/all_config.yaml"
  [[ -s "$SOURCE_CHECKPOINT" && -s "$source_config" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$source_config" <<'PY'
import sys, torch, yaml
payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
arch = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))["arch"]
assert int(payload["step"]) == 20000
assert "model_state_dict" in payload
assert int(arch["hidden_size"]) == 512
assert int(arch["L_cycles"]) == 2
assert int(arch["L_layers"]) == 2
assert int(arch.get("routed_num_experts", 0)) == 0
PY
}

validate_adaptation() {
  [[ -s "$FINAL_CHECKPOINT" && -s "$ADAPT_DIR/step_6000" && -s "$ADAPT_DIR/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE_CHECKPOINT" "$TRAIN_STEPS" "$TRAIN_BATCH" \
    "$TRAINING_STRATEGY" "$TOURNAMENT_INTERVAL" "$TOURNAMENT_BATCH" "$TOURNAMENT_TARGET_MODE" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
source, steps, batch = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
strategy, tournament_interval, tournament_batch, target_mode = (
    sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
)
adaptation = report["adaptation"]
config, arch = adaptation["config"], adaptation["config"]["arch"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(adaptation["optimizer_steps"]) == steps
assert int(adaptation["global_batch_size"]) == batch
assert int(arch["hidden_size"]) == 512 and int(arch["L_cycles"]) == 2
assert arch["routed_execution_mode"] == "top2_adapters"
assert arch["routed_training_strategy"] == strategy
assert arch["token_weight_sharing"] == "none"
assert int(config["routed_tournament_interval"]) == tournament_interval
assert int(config["routed_tournament_batch_size"]) == tournament_batch
assert config["routed_tournament_target_mode"] == target_mode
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

run_eval() {
  local label="$1" step="$2"
  shift 2
  local output="$GROUP_ROOT/ema_step_$step/$label"
  if validate_metrics "$output" "$step"; then
    echo "[pretrained-cooperative] eval already complete step=$step policy=$label"
    return
  fi
  echo "[pretrained-cooperative] $(date -Is) eval step=$step policy=$label batch=$EVAL_BATCH"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$ADAPT_DIR/step_$step" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" "$@"
  validate_metrics "$output" "$step"
}

log_eval() {
  local label="$1" step="$2" log_step="$3"
  local root="$GROUP_ROOT/ema_step_$step/$label"
  [[ -e "$root/.wandb_logged" ]] && return
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$(metrics_path "$root" "$step")" \
    --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
    --checkpoint-step "$step" --log-step "$log_step" --metric-prefix "${label}_step${step}"
  touch "$root/.wandb_logged"
}

validate_source || { echo "invalid source checkpoint: $SOURCE_CHECKPOINT" >&2; exit 1; }
"$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" "$TRAIN_STEPS" "$TRAIN_BATCH" "$EVAL_BATCH" "$WANDB_RUN_ID" \
  "$TRAINING_STRATEGY" "$TOURNAMENT_INTERVAL" "$TOURNAMENT_BATCH" "$TOURNAMENT_TARGET_MODE" <<'PY'
import json, os, sys
from pathlib import Path
output, source, data = map(Path, sys.argv[1:4])
steps, train_batch, eval_batch = map(int, sys.argv[4:7])
strategy = sys.argv[8]
tournament_interval, tournament_batch = map(int, sys.argv[9:11])
target_mode = sys.argv[11]
payload = {
    "format_version": 1,
    "hypothesis": "pretrained hard-load-balanced cooperative routes add conditional capacity without sacrificing the dense source function",
    "source": {"checkpoint": str(source), "pretraining_steps": 20000, "width": 512, "trained_recurrences": 2},
    "conversion": {"dense_layer_0": "anchor", "dense_layer_1": "shared expert", "route_adapters": "zero initialized"},
    "training": {"optimizer_steps": steps, "batch_size": train_batch, "route_policy": strategy, "tournament_interval": tournament_interval, "tournament_batch": tournament_batch, "tournament_target_mode": target_mode},
    "evaluation": {"views": 32, "batch_size": eval_batch, "policies": ["learned", "centered learned", "capacity learned", "coherent fixed-route ensemble", "balanced random", "six fixed pairs"]},
    "wandb_run_id": sys.argv[7],
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

echo "[pretrained-cooperative] $(date -Is) train=${TRAIN_STEPS}x${TRAIN_BATCH} eval_batch=$EVAL_BATCH"
if validate_adaptation; then
  echo "[pretrained-cooperative] reusing validated training artifacts"
else
  if [[ -s "$FINAL_CHECKPOINT" ]]; then
    echo "invalid final checkpoint: $FINAL_CHECKPOINT" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" --output-dir "$ADAPT_DIR" \
      --adapt-epochs 24000 --max-steps "$TRAIN_STEPS" --log-every 50 \
      --checkpoint-every 500 --recovery-keep 2 --ema-snapshot-every 6000 \
      --resume --wandb-mode online --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
      "global_batch_size=$TRAIN_BATCH"
  validate_adaptation
fi

run_eval learned 6000
log_eval learned 6000 12001

run_eval learned 12000
run_eval capacity 12000 "arch.routed_inference_strategy=capacity_learned"
run_eval centered 12000 "arch.routed_inference_strategy=centered_learned"
run_eval fixed_ensemble 12000 "arch.routed_inference_strategy=balanced_fixed"
run_eval random 12000 "arch.routed_inference_strategy=random"
for route in 0 1 2 3 4 5; do
  run_eval "fixed_route_$route" 12000 "+arch.routed_forced_expert=$route"
done

log_eval learned 12000 12002
log_eval capacity 12000 12003
log_eval centered 12000 12004
log_eval fixed_ensemble 12000 12005
log_eval random 12000 12006
for route in 0 1 2 3 4 5; do
  log_eval "fixed_route_$route" 12000 "$((12007 + route))"
done

"$PYTHON_BIN" scripts/summarize_cooperative_r2lm.py \
  --root "$GROUP_ROOT/ema_step_12000" --step 12000 --views 32 --batch-size "$EVAL_BATCH"
touch "$GROUP_ROOT/done"
echo "[pretrained-cooperative] $(date -Is) complete summary=$GROUP_ROOT/ema_step_12000/summary.json"
