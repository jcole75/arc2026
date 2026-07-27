#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
STEP="${DRM_CHECKPOINT_STEP:-6000}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_$STEP}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w256_cooperative_r2lm_capacity_tournament_only_eval}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-512}"
SCREEN_SUMMARY="$GROUP_ROOT/ema_step_$STEP/adapter_scale_screen_airv8/summary.json"
OUTPUT="$GROUP_ROOT/ema_step_$STEP/selected_adapter_scale_airv32"

mkdir -p "$OUTPUT/.locks"
exec 9>"$OUTPUT/.locks/worker.lock"
flock -n 9 || { echo "[selected-scale] another worker owns $OUTPUT" >&2; exit 1; }
exec > >(tee -a "$OUTPUT/worker.log") 2>&1
cd "$ROOT_DIR"

[[ -s "$CHECKPOINT" && -s "$SCREEN_SUMMARY" ]] || {
  echo "missing checkpoint or scale-screen summary" >&2
  exit 1
}
label="$(jq -r '.selected.policy' "$SCREEN_SUMMARY")"
policy="${label%_scale_*}"
scale_token="${label##*_scale_}"
scale="${scale_token/p/.}"
metrics="$OUTPUT/step_$STEP/metrics.json"

if [[ "$scale" == "1.0" && ! -e "$OUTPUT/step_$STEP" ]]; then
  case "$policy" in
    centered_learned) diagnostic_label="centered" ;;
    standardized_learned) diagnostic_label="standardized" ;;
    capacity_learned) diagnostic_label="capacity" ;;
    balanced_fixed) diagnostic_label="fixed_ensemble" ;;
    *) diagnostic_label="" ;;
  esac
  diagnostic_step="$GROUP_ROOT/ema_step_$STEP/policy_diagnostic/${diagnostic_label:-missing}/step_$STEP"
  if [[ -s "$diagnostic_step/metrics.json" ]]; then
    # The scale-one selected policy is byte-for-byte the matched AIRV-32
    # diagnostic already completed immediately before this script.
    ln -s "$diagnostic_step" "$OUTPUT/step_$STEP"
  fi
fi

if [[ ! -s "$metrics" ]]; then
  echo "[selected-scale] $(date -Is) label=$label policy=$policy scale=$scale"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$OUTPUT" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" \
      "arch.routed_inference_strategy=$policy" \
      "arch.routed_adapter_eval_scale=$scale"
fi

"$PYTHON_BIN" - "$metrics" "$SCREEN_SUMMARY" "$OUTPUT/selection.json" "$label" "$policy" "$scale" <<'PY'
import json, os, sys
from pathlib import Path
metrics_path, screen_path, output = map(Path, sys.argv[1:4])
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
screen = json.loads(screen_path.read_text(encoding="utf-8"))
payload = {
    "label": sys.argv[4],
    "policy": sys.argv[5],
    "adapter_eval_scale": float(sys.argv[6]),
    "selection_protocol": screen["selection_protocol"],
    "selection_row": screen["selected"],
    "airv32_metrics_path": str(metrics_path),
    "airv32_metrics": metrics["metrics"],
    "airv32_benchmark": metrics["benchmark"],
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

touch "$OUTPUT/done"
echo "[selected-scale] $(date -Is) complete selection=$OUTPUT/selection.json"
