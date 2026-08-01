#!/usr/bin/env bash
set -Eeuo pipefail

# Exact-resume one easy24 arm beyond step 4000 for a preregistered wall-clock
# match.  The caller supplies an immutable, dedicated output namespace.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
ARM="${DRM_ELASTIC_WALLCLOCK_ARM:-}"
TARGET_STEP="${DRM_ELASTIC_WALLCLOCK_TARGET_STEP:-}"
RESUME_STATE="${DRM_ELASTIC_WALLCLOCK_RESUME_STATE:-}"
SOURCE_CHECKPOINT="${DRM_ELASTIC_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_ELASTIC_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_PATH="${DRM_ELASTIC_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_ELASTIC_WALLCLOCK_OUTPUT_ROOT:-}"
BATCH="${DRM_ELASTIC_WALLCLOCK_BATCH:-}"
EVAL_BATCH="${DRM_ELASTIC_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_ELASTIC_WANDB_MODE:-online}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

config_for_arm() {
  case "$1" in
    elastic_fixed)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval ;;
    elastic_variable)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_halt_detached_eval ;;
    elastic_ilsd)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_ilsd_halt_detached_eval ;;
    elastic_variable_ilsd)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_ilsd_halt_detached_eval ;;
    *) echo "unsupported wall-clock arm: $1" >&2; return 2 ;;
  esac
}

[[ -n "$ARM" ]] || { echo "DRM_ELASTIC_WALLCLOCK_ARM is required" >&2; exit 2; }
[[ "$TARGET_STEP" =~ ^[0-9]+$ ]] && (( TARGET_STEP > 4000 )) || {
  echo "DRM_ELASTIC_WALLCLOCK_TARGET_STEP must be an integer >4000" >&2
  exit 2
}
[[ "$BATCH" =~ ^[1-9][0-9]*$ ]] || {
  echo "DRM_ELASTIC_WALLCLOCK_BATCH must be positive" >&2
  exit 2
}
[[ -n "$OUTPUT_ROOT" ]] || {
  echo "DRM_ELASTIC_WALLCLOCK_OUTPUT_ROOT is required" >&2
  exit 2
}
CONFIG="$(config_for_arm "$ARM")"
ADAPT_EPOCHS="$(( ((TARGET_STEP + 999) / 1000) * 5000 ))"
if (( ADAPT_EPOCHS < 15000 )); then
  ADAPT_EPOCHS=15000
fi
[[ -s "$ROOT_DIR/configs/$CONFIG.yaml" ]] || {
  echo "missing wall-clock config: $CONFIG" >&2
  exit 1
}
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[dry-run] wall-clock extension arm=$ARM source_step=4000 target=$TARGET_STEP batch=$BATCH adapt_epochs=$ADAPT_EPOCHS config=$CONFIG output=$OUTPUT_ROOT"
  exit 0
fi

mark_blocked() {
  local status=$?
  trap - ERR INT TERM
  mkdir -p "$OUTPUT_ROOT"
  printf '[%s] wall-clock extension failed status=%s\n' \
    "$(date -Is)" "$status" | tee -a "$OUTPUT_ROOT/BLOCKED"
  (( status != 0 )) || status=1
  exit "$status"
}
trap mark_blocked ERR INT TERM

for required in "$PYTHON_BIN" "$SOURCE_CHECKPOINT" "$RESUME_STATE" \
  "$DATA_PATH/train/dataset.json"; do
  [[ -e "$required" ]] || { echo "missing wall-clock dependency: $required" >&2; exit 1; }
done
[[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo "wall-clock source checkpoint SHA mismatch" >&2
  exit 1
}
mkdir -p "$OUTPUT_ROOT"
[[ ! -e "$OUTPUT_ROOT/BLOCKED" ]] || {
  echo "wall-clock namespace is BLOCKED: $OUTPUT_ROOT" >&2
  exit 1
}
if [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "wall-clock extension already complete: $OUTPUT_ROOT"
  exit 0
fi
exec > >(tee -a "$OUTPUT_ROOT/extension.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" - "$RESUME_STATE" "$SOURCE_CHECKPOINT" <<'PY'
from pathlib import Path
import sys
import torch

state_path, source_path = map(Path, sys.argv[1:])
payload = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)
assert payload.get("stage") == "full_weight_ttt_training_state"
assert int(payload.get("step", -1)) == 4000
assert int(payload.get("dataloader_batches_consumed", -1)) == 4000
assert payload.get("source_checkpoint") == str(source_path)
assert isinstance(payload.get("optimizer_state_dicts"), (list, tuple))
assert len(payload["optimizer_state_dicts"]) > 0
assert isinstance(payload.get("ema_state_dict"), dict)
print("validated optimizer-bearing step-4000 wall-clock source")
PY

"$PYTHON_BIN" - "$OUTPUT_ROOT/protocol.json" "$ARM" "$CONFIG" \
  "$TARGET_STEP" "$BATCH" "$RESUME_STATE" "$SOURCE_CHECKPOINT" <<'PY'
import json
from pathlib import Path
import sys

output, arm, config, target, batch, state, source = sys.argv[1:]
payload = {
    "schema_version": 1,
    "purpose": "exact-resume easy24 wall-clock match extension",
    "arm": arm,
    "config": config,
    "source_optimizer_step": 4000,
    "target_optimizer_step": int(target),
    "batch": int(batch),
    "resume_state": str(Path(state).resolve()),
    "resume_state_size": Path(state).stat().st_size,
    "original_source_checkpoint": str(Path(source).resolve()),
}
rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
path = Path(output)
if path.exists() and path.read_text() != rendered:
    raise SystemExit(f"immutable wall-clock protocol mismatch: {path}")
path.write_text(rendered)
PY

"$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
  --config-name "$CONFIG" --checkpoint "$SOURCE_CHECKPOINT" \
  --data-path "$DATA_PATH" --output-dir "$OUTPUT_ROOT" \
  --adapt-epochs "$ADAPT_EPOCHS" --max-steps "$TARGET_STEP" --checkpoint-every 250 \
  --recovery-keep 4 --resume-from "$RESUME_STATE" \
  --wandb-mode "$WANDB_MODE" \
  --wandb-run-name "elastic_wallclock_${ARM}_from4000_to${TARGET_STEP}" \
  "global_batch_size=$BATCH" "run_name=elastic_wallclock_${ARM}_${TARGET_STEP}" \
  "++disable_compile=true" "optimizer=muon" "lr=0.0001" "muon_lr=0.002" \
  "muon_momentum=0.95" "lr_warmup_steps=0" "lr_min_ratio=1.0" \
  "save_optimizer_state=false" "seed=0"

[[ -s "$OUTPUT_ROOT/step_$TARGET_STEP" ]] || {
  echo "wall-clock extension lacks EMA target checkpoint" >&2; exit 1;
}
[[ -s "$OUTPUT_ROOT/training_state_step_$TARGET_STEP.pt" ]] || {
  echo "wall-clock extension lacks live optimizer target checkpoint" >&2; exit 1;
}

for view in ema live; do
  if [[ "$view" == ema ]]; then
    checkpoint="$OUTPUT_ROOT/step_$TARGET_STEP"
  else
    checkpoint="$OUTPUT_ROOT/training_state_step_$TARGET_STEP.pt"
  fi
  eval_root="$OUTPUT_ROOT/eval_${view}_step_$TARGET_STEP"
  "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
    --config-name "$CONFIG" --checkpoint "$checkpoint" \
    --output-dir "$eval_root" --step "$TARGET_STEP" \
    "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA_PATH]" \
    "data_paths_test=[$DATA_PATH]" \
    "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
    "++disable_compile=true"
done

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$ARM" "$TARGET_STEP" <<'PY'
import json
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1]); arm = sys.argv[2]; target = int(sys.argv[3])
report = json.loads((root / "finetune_report.json").read_text())
assert int(report["adaptation"]["fresh_stage_initial_step"]) == 4000
assert int(report["adaptation"]["optimizer_steps"]) == target
timing_seconds = float(report["timing_window"]["seconds"])
save_seconds = sum(
    float(item["save_seconds"])
    for item in report["adaptation"]["recovery_snapshots"]
    if 4000 < int(item["optimizer_step"]) < target
)
compute_seconds = timing_seconds - save_seconds
assert compute_seconds > 0
rows = []
for view in ("ema", "live"):
    metrics_path = root / f"eval_{view}_step_{target}" / f"step_{target}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text())["metrics"]
    aggregate = metrics["all"]
    accuracy = float(aggregate["accuracy"])
    predictions_path = metrics_path.parent / "predictions" / "all_preds.pt"
    if predictions_path.is_file():
        predictions = torch.load(predictions_path, map_location="cpu", weights_only=False)
        if "puzzle_identifiers" in predictions:
            labels = predictions["labels"]; preds = predictions["preds"]
            valid = labels != -100; views = predictions["puzzle_identifiers"] != 0
            per_view = ((preds == labels) & valid).sum(1).float() / valid.sum(1).clamp_min(1)
            if views.any(): accuracy = float(per_view[views].mean())
    rows.append({
        "arm": arm, "step": target, "weight_view": view,
        "invocation_steps": target - 4000,
        "compute_seconds": compute_seconds,
        "accuracy": accuracy, "lm_loss": float(aggregate["lm_loss"]),
        "pass_at_1": float(metrics["ARC/pass@1"]),
        "pass_at_2": float(metrics["ARC/pass@2"]),
        "pass_at_32": float(metrics["ARC/pass@32"]),
    })
(root / "extension_summary.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
PY

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] wall-clock extension complete arm=$ARM target=$TARGET_STEP"
