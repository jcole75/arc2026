#!/usr/bin/env bash
set -euo pipefail

# Run the promoted support-state branches through a substantially longer,
# branch-matched TTT stage and the complete 1,000-view AIRV suite. Control uses
# the ordinary reconstruction objective; InfoNCE and VICReg retain the same
# calibrated auxiliary objectives used by their 20k continuations.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
SOURCE_GROUP_ID="${DRM_SOURCE_GROUP_ID:-support_aux_20k_ablation_20260717}"
GROUP_ID="${DRM_GROUP_ID:-support_aux_longttt20k_airv1000_20260718}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"

mkdir -p "$GROUP_ROOT"

validate_adaptation() {
  local report="$1" source_checkpoint="$2" expected_loss="$3" expected_weight="$4"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$source_checkpoint" "$expected_loss" \
    "$expected_weight" "$TTT_STEPS" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

report_path, source_checkpoint, expected_loss, expected_weight, expected_steps = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(adaptation["optimizer_steps"]) == int(expected_steps)
assert config["support_aux_loss"] == expected_loss
assert math.isclose(
    float(config["support_aux_weight"]),
    float(expected_weight),
    rel_tol=0.0,
    abs_tol=1e-12,
)
assert int(config["support_aux_warmup_steps"]) == (0 if expected_loss == "none" else 2000)
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  local metrics="$1" adapted_checkpoint="$2"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$adapted_checkpoint" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, adapted_checkpoint = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == adapted_checkpoint
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

run_branch() {
  local branch="$1" config_name="$2" expected_loss="$3" expected_weight="$4"
  local source_checkpoint="$REMOTE_BASE/checkpoints/${SOURCE_GROUP_ID}_${branch}/step_20000"
  local run_name="${branch}_source20k_ttt20k_aux_${expected_loss}_airv_aug1000_20260718"
  local adapt_dir="$REMOTE_BASE/checkpoints/support_aux_long_ttt/$GROUP_ID/$run_name"
  local eval_dir="$GROUP_ROOT/$branch"
  local report="$adapt_dir/finetune_report.json"
  local adapted_checkpoint="$adapt_dir/step_${TTT_STEPS}"
  local metrics="$eval_dir/step_${TTT_STEPS}/metrics.json"

  if [[ ! -s "$source_checkpoint" ]]; then
    echo "[long-ttt] source checkpoint is missing: $source_checkpoint" >&2
    exit 1
  fi
  if [[ ! -d "$DATA_PATH" ]]; then
    echo "[long-ttt] evaluation dataset is missing: $DATA_PATH" >&2
    exit 1
  fi

  if validate_metrics "$metrics" "$adapted_checkpoint"; then
    echo "[long-ttt] branch=$branch already complete metrics=$metrics"
    printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
    return
  fi

  if validate_adaptation "$report" "$source_checkpoint" "$expected_loss" "$expected_weight"; then
    echo "[long-ttt] branch=$branch reusing validated adaptation=$adapted_checkpoint"
  else
    if [[ -e "$report" || -e "$adapted_checkpoint" ]]; then
      echo "[long-ttt] branch=$branch found invalid existing adaptation in $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    echo "[long-ttt] adapting branch=$branch config=$config_name loss=$expected_loss"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every 100 \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation "$report" "$source_checkpoint" "$expected_loss" "$expected_weight"
  fi

  echo "[long-ttt] evaluating branch=$branch AIRV-1000 batch=$EVAL_BATCH_SIZE"
  mkdir -p "$eval_dir"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$config_name" \
      --checkpoint "$adapted_checkpoint" \
      --output-dir "$eval_dir" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics" "$adapted_checkpoint"
  printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
}

echo "[long-ttt] order=control,infonce,vicreg ttt_steps=$TTT_STEPS airv_views=1000"
run_branch control cfg_full_ttt_airv_support_eval none 0.0
run_branch infonce cfg_full_ttt_airv_support_infonce_eval infonce 0.005
run_branch vicreg cfg_full_ttt_airv_support_vicreg_eval vicreg 0.02

CONTROL_METRICS="$(<"$GROUP_ROOT/control_metrics_path.txt")"
INFONCE_METRICS="$(<"$GROUP_ROOT/infonce_metrics_path.txt")"
VICREG_METRICS="$(<"$GROUP_ROOT/vicreg_metrics_path.txt")"
"$PYTHON_BIN" "$ROOT_DIR/scripts/summarize_support_aux_ablation.py" \
  --metrics "control=$CONTROL_METRICS" \
  --metrics "infonce=$INFONCE_METRICS" \
  --metrics "vicreg=$VICREG_METRICS" \
  --output "$GROUP_ROOT/summary.json"

echo "[long-ttt] complete summary=$GROUP_ROOT/summary.json"
