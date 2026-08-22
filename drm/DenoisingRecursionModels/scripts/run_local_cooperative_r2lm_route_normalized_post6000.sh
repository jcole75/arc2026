#!/usr/bin/env bash
set -euo pipefail

# Wait for the resumed 6k worker, run the broad AIRV-8 routing screen, then
# promote the two best deterministic policies plus the coherent ensemble and
# all six fixed routes to the full AIRV-32 complementarity diagnostic.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_route_normalized_margin_tournament6k_20260722}"
GROUP_ROOT="$ROOT_DIR/results/$GROUP_ID"
CHECKPOINT="$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_6000"
CONFIG_NAME="cfg_local_arc1_easy_support_w256_cooperative_r2lm_group_capacity_balanced_centered_margin_tournament_eval"
AIRV8_DATA="$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1"
AIRV32_DATA="$ROOT_DIR/data/arc1_easy24_aug32"
DIAG_ROOT="$GROUP_ROOT/ema_step_6000/policy_diagnostic"
FINAL_ROOT="$GROUP_ROOT/ema_step_6000/final_airv32_diagnostic"
SELECTION="$GROUP_ROOT/ema_step_6000/airv8_policy_selection.json"

echo "[route-normalized-post6000] $(date -Is) waiting for base worker"
while [[ ! -e "$GROUP_ROOT/done" ]]; do
  sleep 10
done

# Backfill only the newly added window-aligned policies on the preserved
# midpoint checkpoint. Existing 16-policy artifacts validate and skip.
env \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_CHECKPOINT="$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_3000" \
  DRM_CONFIG_NAME="$CONFIG_NAME" \
  DRM_CHECKPOINT_STEP=3000 \
  DRM_VIEWS_PER_TASK=8 \
  DRM_DATA_PATH="$AIRV8_DATA" \
  DRM_WANDB_RUN_NAME=cooperative-r2lm-w256-group-capacity-balanced-centered-route-normalized-margin-tournament-arc1easy-6k-cont3000 \
  DRM_WANDB_RUN_ID=coopr2lmgcapbalcentroutenormmarginw256arc1easy6kcont3000 \
  DRM_WANDB_LOG_STEP_BASE=8000 \
  "$ROOT_DIR/scripts/run_local_cooperative_r2lm_capacity_step3000_diagnostics.sh"

# Reuse the matched learned/random/fixed AIRV-8 evaluations already produced
# by the base runner.  The expanded diagnostic validates them before skipping.
mkdir -p "$DIAG_ROOT"
for label in learned random fixed_route_0 fixed_route_1 fixed_route_2 fixed_route_3 fixed_route_4 fixed_route_5; do
  if [[ ! -e "$DIAG_ROOT/$label" && -d "$GROUP_ROOT/ema_step_6000/$label" ]]; then
    cp -a "$GROUP_ROOT/ema_step_6000/$label" "$DIAG_ROOT/$label"
  fi
done

env \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_CHECKPOINT="$CHECKPOINT" \
  DRM_CONFIG_NAME="$CONFIG_NAME" \
  DRM_CHECKPOINT_STEP=6000 \
  DRM_VIEWS_PER_TASK=8 \
  DRM_DATA_PATH="$AIRV8_DATA" \
  DRM_WANDB_RUN_NAME=cooperative-r2lm-w256-group-capacity-balanced-centered-route-normalized-margin-tournament-arc1easy-6k-cont3000 \
  DRM_WANDB_RUN_ID=coopr2lmgcapbalcentroutenormmarginw256arc1easy6kcont3000 \
  DRM_WANDB_LOG_STEP_BASE=9000 \
  "$ROOT_DIR/scripts/run_local_cooperative_r2lm_capacity_step3000_diagnostics.sh"

"$PYTHON_BIN" - "$DIAG_ROOT/summary.json" "$SELECTION" <<'PY'
import json, os, sys
from pathlib import Path

summary_path, output = map(Path, sys.argv[1:])
summary = json.loads(summary_path.read_text(encoding="utf-8"))
entries = [
    ("learned", "learned_step_router", "learned"),
    ("capacity", "capacity_learned_step_router", "capacity_learned"),
    ("centered", "centered_learned_step_router", "centered_learned"),
    ("standardized", "standardized_learned_step_router", "standardized_learned"),
    ("group_learned", "group_learned_step_router", "group_learned"),
    ("group_capacity", "group_capacity_step_router", "group_capacity_learned"),
    ("group_centered", "group_centered_step_router", "group_centered_learned"),
    ("group_standardized", "group_standardized_step_router", "group_standardized_learned"),
    ("supervised_window_standardized", "supervised_window_standardized_step_router", "supervised_window_standardized"),
    ("supervised_window_sticky", "supervised_window_sticky_standardized_step_router", "supervised_window_sticky_standardized"),
    ("supervised_window_group_warmup", "supervised_window_group_warmup_standardized_step_router", "supervised_window_group_warmup_standardized"),
    ("supervised_window_soft", "supervised_window_soft_standardized_step_router", "supervised_window_soft_standardized"),
    ("fixed_ensemble", "coherent_fixed_route_ensemble", "balanced_fixed"),
]
rows = []
for label, key, strategy in entries:
    row = summary.get(key)
    if row is not None:
        rows.append({"label": label, "strategy": strategy, "airv8": row})
rank = lambda item: tuple(item["airv8"][f"pass@{k}"] for k in (32, 10, 5, 2, 1)) + (item["airv8"]["dense_accuracy"], -item["airv8"]["evaluation_seconds"])
rows.sort(key=rank, reverse=True)
selected = rows[:2]
if not any(item["label"] == "fixed_ensemble" for item in selected):
    selected.append(next(item for item in rows if item["label"] == "fixed_ensemble"))
payload = {
    "format_version": 1,
    "selection_protocol": "AIRV-8 pass curve, dense accuracy, then runtime",
    "ranked_deterministic_policies": rows,
    "selected": selected,
    "airv32_labels": [item["label"] for item in selected],
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

validate_metrics() {
  local label="$1"
  local metrics="$FINAL_ROOT/$label/step_6000/metrics.json"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$CHECKPOINT" <<'PY'
import json, math, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
assert len(json.loads((Path(sys.argv[1]).parent / "evaluators/ARC/candidate_diagnostics.json").read_text())["queries"]) == 24
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
PY
}

run_eval() {
  local label="$1"
  shift
  if validate_metrics "$label"; then
    echo "[route-normalized-post6000] AIRV-32 label=$label already complete"
    return
  fi
  local output="$FINAL_ROOT/$label"
  mkdir -p "$output"
  echo "[route-normalized-post6000] $(date -Is) AIRV-32 label=$label"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$output" global_batch_size=512 \
      "data_paths=[$AIRV32_DATA]" "data_paths_test=[$AIRV32_DATA]" "$@"
  validate_metrics "$label"
}

mkdir -p "$FINAL_ROOT"
while IFS=$'\t' read -r label strategy; do
  run_eval "$label" "arch.routed_inference_strategy=$strategy"
done < <("$PYTHON_BIN" - "$SELECTION" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1]))["selected"]:
    print(f"{row['label']}\t{row['strategy']}")
PY
)
for route in 0 1 2 3 4 5; do
  run_eval "fixed_route_$route" "+arch.routed_forced_expert=$route"
done

"$PYTHON_BIN" "$ROOT_DIR/scripts/summarize_cooperative_r2lm_final_airv32.py" \
  --root "$FINAL_ROOT" --step 6000 --selection "$SELECTION"
touch "$FINAL_ROOT/done"
echo "[route-normalized-post6000] $(date -Is) complete summary=$FINAL_ROOT/summary.json"
