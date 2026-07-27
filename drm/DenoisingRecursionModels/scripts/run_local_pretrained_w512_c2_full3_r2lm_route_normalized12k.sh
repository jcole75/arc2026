#!/usr/bin/env bash
set -euo pipefail

# Pretrained compact full-rank R²LM.  Train to 12k, pausing at the atomic 6k
# EMA snapshot for a cheap AIRV-8 gate, then run the complete AIRV-32 routing
# and fixed-expert diagnostic at the final checkpoint.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_pretrained_w512_c2_full3_r2lm_route_normalized12k_20260722}"
GROUP_ROOT="$ROOT_DIR/results/$GROUP_ID"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/$GROUP_ID"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
ADAPT_DIR="$CHECKPOINT_ROOT/adapted/full3"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
AIRV8_DATA="${DRM_AIRV8_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1}"
CONFIG_NAME="cfg_local_arc1_easy_support_w512_c2_r2lm_full3_route_normalized_eval"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-12000}"
MID_STEP="${DRM_MID_STEP:-$((TRAIN_STEPS / 2))}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-64}"
TRAIN_LR="${DRM_TRAIN_LR:-0.0001}"
LR_WARMUP_STEPS="${DRM_LR_WARMUP_STEPS:-2000}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-1024}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-pretrained-w512-c2-full3-r2lm-route-normalized-12k}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-prew512c2full3r2lmroutenorm12k20260722}"

mkdir -p "$GROUP_ROOT/.locks" "$CHECKPOINT_ROOT"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[full3-r2lm] another worker owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_metrics() {
  local root="$1" step="$2" metrics
  metrics="$root/step_$step/metrics.json"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$ADAPT_DIR/step_$step" <<'PY'
import json, math, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
diagnostics = json.loads((Path(sys.argv[1]).parent / "evaluators/ARC/candidate_diagnostics.json").read_text(encoding="utf-8"))
assert len(diagnostics["queries"]) == 24
PY
}

run_eval() {
  local phase="$1" label="$2" step="$3" views_data="$4"
  shift 4
  local output="$GROUP_ROOT/$phase/$label"
  if validate_metrics "$output" "$step"; then
    echo "[full3-r2lm] eval already complete phase=$phase policy=$label"
    return
  fi
  echo "[full3-r2lm] $(date -Is) eval phase=$phase policy=$label"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$ADAPT_DIR/step_$step" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$views_data]" "data_paths_test=[$views_data]" "$@"
  validate_metrics "$output" "$step"
}

run_policy_set() {
  local phase="$1" step="$2" data="$3"
  "$PYTHON_BIN" scripts/summarize_routed_expert_geometry.py \
    --checkpoint "$ADAPT_DIR/step_$step" --source "$SOURCE_CHECKPOINT" \
    --output "$GROUP_ROOT/$phase/expert_geometry.json"
  run_eval "$phase" learned "$step" "$data"
  run_eval "$phase" standardized "$step" "$data" arch.routed_inference_strategy=standardized_learned
  run_eval "$phase" group_standardized "$step" "$data" arch.routed_inference_strategy=group_standardized_learned
  run_eval "$phase" group_capacity "$step" "$data" arch.routed_inference_strategy=group_capacity_learned
  run_eval "$phase" fixed_ensemble "$step" "$data" arch.routed_inference_strategy=balanced_fixed
  run_eval "$phase" random "$step" "$data" arch.routed_inference_strategy=random
  for route in 0 1 2; do
    run_eval "$phase" "fixed_route_$route" "$step" "$data" "+arch.routed_forced_expert=$route"
  done
  "$PYTHON_BIN" scripts/summarize_cooperative_r2lm.py \
    --root "$GROUP_ROOT/$phase" --step "$step" \
    --views "$([[ "$data" == "$AIRV8_DATA" ]] && echo 8 || echo 32)" \
    --batch-size "$EVAL_BATCH" --route-names L1 L2 L3
}

log_policy_set() {
  local phase="$1" step="$2" log_step="$3" label metrics
  for label in learned standardized group_standardized group_capacity fixed_ensemble random fixed_route_0 fixed_route_1 fixed_route_2; do
    metrics="$GROUP_ROOT/$phase/$label/step_$step/metrics.json"
    [[ -s "$metrics" ]] || { echo "missing metrics for W&B: $metrics" >&2; return 1; }
    if [[ -e "$GROUP_ROOT/$phase/$label/.wandb_logged" ]]; then
      continue
    fi
    "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
      --metrics "$metrics" --project "$WANDB_PROJECT" \
      --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
      --checkpoint-step "$step" --log-step "$log_step" \
      --metric-prefix "${phase}_${label}"
    touch "$GROUP_ROOT/$phase/$label/.wandb_logged"
    log_step=$((log_step + 1))
  done
}

"$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" "$TRAIN_STEPS" "$TRAIN_BATCH" "$EVAL_BATCH" "$WANDB_RUN_ID" <<'PY'
import json, os, sys, torch, yaml
from pathlib import Path
output, source, data = map(Path, sys.argv[1:4])
payload = torch.load(source, map_location="cpu", weights_only=False)
source_config = yaml.safe_load((source.parent / "all_config.yaml").read_text(encoding="utf-8"))
arch = source_config["arch"]
assert int(arch["hidden_size"]) == 512 and int(arch["L_cycles"]) == 2 and int(arch["L_layers"]) == 2
protocol = {
    "format_version": 1,
    "hypothesis": "three full-rank optional layers create stronger complementary specialists than six low-rank pair routes while preserving dense compute and initialization",
    "source": {"checkpoint": str(source), "checkpoint_step": int(payload["step"]), "stage": payload.get("stage", "pretraining"), "width": 512, "trained_recurrences": 2},
    "conversion": {"dense_layer_0": "anchor", "dense_layer_1": "cloned exactly into experts L1/L2/L3", "route_tensors": "zero initialized"},
    "training": {"optimizer_steps": int(sys.argv[4]), "batch_size": int(sys.argv[5]), "execution": "puzzle-group exact capacity", "router_targets": "balanced centered winners with per-route normalized margin mass", "tournament_interval": 8, "tournament_batch": 6},
    "evaluation": {"midpoint": "AIRV-8 at half the specialization budget", "final": "AIRV-32 at the final checkpoint", "batch_size": int(sys.argv[6]), "policies": ["learned", "standardized", "group standardized", "group capacity", "coherent fixed ensemble", "random", "three fixed experts"]},
    "promotion_gate": {"solves": "deployable pass@32 >= dense 17/24 or fixed-expert oracle shows complementary upside", "routing": "deployable policy captures oracle gain and beats random/fixed", "speed_seconds": 75},
    "wandb_run_id": sys.argv[7],
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

echo "[full3-r2lm] $(date -Is) train=$TRAIN_STEPS batch=$TRAIN_BATCH"
mkdir -p "$ADAPT_DIR"
env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
  "$PYTHON_BIN" finetune_checkpoint.py \
    --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$DATA_PATH" --output-dir "$ADAPT_DIR" \
    --adapt-epochs 24000 --max-steps "$TRAIN_STEPS" --log-every 25 \
    --checkpoint-every 500 --recovery-keep 2 --ema-snapshot-every "$MID_STEP" \
    --resume --wandb-mode online --wandb-project "$WANDB_PROJECT" \
    --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
    "global_batch_size=$TRAIN_BATCH" "lr=$TRAIN_LR" \
    "lr_warmup_steps=$LR_WARMUP_STEPS" &
trainer_pid=$!
echo "$trainer_pid" > "$GROUP_ROOT/trainer.pid"
trainer_resumed=1
resume_trainer() {
  if [[ "$trainer_resumed" -eq 0 ]] && kill -0 "$trainer_pid" 2>/dev/null; then
    kill -CONT "$trainer_pid" 2>/dev/null || true
    trainer_resumed=1
  fi
}
trap resume_trainer EXIT INT TERM

while kill -0 "$trainer_pid" 2>/dev/null && [[ ! -s "$ADAPT_DIR/step_$MID_STEP" ]]; do
  sleep 10
done
if [[ -s "$ADAPT_DIR/step_$MID_STEP" ]] && kill -0 "$trainer_pid" 2>/dev/null; then
  kill -STOP "$trainer_pid"
  trainer_resumed=0
  echo "[full3-r2lm] $(date -Is) paused trainer=$trainer_pid for step$MID_STEP AIRV-8"
  run_policy_set "ema_step_${MID_STEP}_airv8" "$MID_STEP" "$AIRV8_DATA"
  kill -CONT "$trainer_pid"
  trainer_resumed=1
  echo "[full3-r2lm] $(date -Is) resumed trainer=$trainer_pid"
fi

set +e
wait "$trainer_pid"
trainer_status=$?
set -e
trainer_resumed=1
if [[ "$trainer_status" -ne 0 ]]; then
  echo "[full3-r2lm] trainer failed status=$trainer_status" >&2
  exit "$trainer_status"
fi
[[ -s "$ADAPT_DIR/step_$TRAIN_STEPS" ]] || { echo "missing final EMA checkpoint" >&2; exit 1; }

run_policy_set "ema_step_${TRAIN_STEPS}_airv32" "$TRAIN_STEPS" "$DATA_PATH"
if [[ -s "$GROUP_ROOT/ema_step_${MID_STEP}_airv8/summary.json" ]]; then
  log_policy_set "ema_step_${MID_STEP}_airv8" "$MID_STEP" "$((TRAIN_STEPS + 1000))"
fi
log_policy_set "ema_step_${TRAIN_STEPS}_airv32" "$TRAIN_STEPS" "$((TRAIN_STEPS + 2000))"
touch "$GROUP_ROOT/done"
echo "[full3-r2lm] $(date -Is) complete"
