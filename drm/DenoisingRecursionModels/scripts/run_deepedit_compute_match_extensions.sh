#!/usr/bin/env bash
set -euo pipefail

# Extend the faster member of each DeepEdit pair until its estimated cumulative
# optimizer time matches the slower 4k member. This runs only when the measured
# gap exceeds three percent.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_DEEPEDIT_SOURCE_CHECKPOINT:?missing source checkpoint}"
DATA_PATH="${DRM_DEEPEDIT_DATA_PATH:?missing data path}"
OUTPUT_ROOT="${DRM_DEEPEDIT_OUTPUT_ROOT:?missing output root}"
EXPERIMENT_ID="${DRM_DEEPEDIT_EXPERIMENT_ID:?missing experiment id}"
EVAL_BATCH="${DRM_DEEPEDIT_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_DEEPEDIT_WANDB_MODE:-online}"
RUN_ROOT="$OUTPUT_ROOT/mechanics/$EXPERIMENT_ID"
PLAN="$OUTPUT_ROOT/compute_match_${EXPERIMENT_ID}.json"

"$PYTHON_BIN" - "$RUN_ROOT" "$PLAN" <<'PY'
import json
import math
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
pairs = (
    ("deep_shared", "deep_phase"),
    ("deep_shared_edit", "deep_phase_edit"),
)


def invocation(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    adaptation = report["adaptation"]
    start = int(adaptation.get("fresh_stage_initial_step", 0))
    stop = int(adaptation["optimizer_steps"])
    timing = report["timing_window"]
    seconds = float(timing["seconds"])
    seconds -= sum(
        float(item["save_seconds"])
        for item in adaptation["recovery_snapshots"]
        if start < int(item["optimizer_step"]) < stop
    )
    return stop - start, seconds


totals = {}
recent_rates = {}
for arm in {arm for pair in pairs for arm in pair}:
    total_seconds = 0.0
    for step in (1000, 4000):
        steps, seconds = invocation(
            root / arm / "reports" / f"finetune_report_step_{step}.json"
        )
        total_seconds += seconds
        if step == 4000:
            recent_rates[arm] = seconds / steps
    totals[arm] = total_seconds

extensions = []
for left, right in pairs:
    slower = left if totals[left] >= totals[right] else right
    faster = right if slower == left else left
    if totals[slower] <= 1.03 * totals[faster]:
        continue
    deficit = totals[slower] - totals[faster]
    extra_steps = int(math.floor(deficit / recent_rates[faster] + 0.5))
    target = 4000 + max(extra_steps, 1)
    extensions.append(
        {
            "arm": faster,
            "reference_arm": slower,
            "target_step": target,
            "source_total_seconds": totals[faster],
            "reference_total_seconds": totals[slower],
            "recent_seconds_per_step": recent_rates[faster],
        }
    )
payload = {
    "schema_version": 1,
    "threshold_fraction": 0.03,
    "totals_through_step_4000": totals,
    "extensions": extensions,
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text(encoding="utf-8") != serialized:
    raise SystemExit(f"immutable compute-match plan mismatch: {output}")
output.write_text(serialized, encoding="utf-8")
print(serialized, end="")
PY

config_for_arm() {
  case "$1" in
    deep_shared)
      echo cfg_local_arc1_easy_support_w1024_c4_halt_detached_eval ;;
    deep_phase)
      echo cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval ;;
    deep_shared_edit)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval ;;
    deep_phase_edit)
      echo cfg_local_arc1_easy_support_w1024_c4_phase_pairs_edit_observed_only_halt_detached_eval ;;
    *) echo "unknown DeepEdit arm: $1" >&2; return 2 ;;
  esac
}

mapfile -t extensions < <(
  "$PYTHON_BIN" - "$PLAN" <<'PY'
import json
import sys
for item in json.load(open(sys.argv[1], encoding="utf-8"))["extensions"]:
    print(f"{item['arm']}\t{item['reference_arm']}\t{item['target_step']}")
PY
)
if (( ${#extensions[@]} == 0 )); then
  echo "[compute-match] all paired 4k runtimes are within three percent"
  exit 0
fi

batch="${EXPERIMENT_ID#arc1easy24_b}"
batch="${batch%%_*}"
for extension in "${extensions[@]}"; do
  IFS=$'\t' read -r arm reference target <<<"$extension"
  config="$(config_for_arm "$arm")"
  arm_root="$RUN_ROOT/$arm"
  echo "[compute-match] extend arm=$arm to=$target reference=$reference"
  "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
    --config-name "$config" \
    --checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output-dir "$arm_root" \
    --adapt-epochs 25000 \
    --max-steps "$target" \
    --checkpoint-every 250 \
    --recovery-keep 6 \
    --resume \
    --wandb-mode "$WANDB_MODE" \
    --wandb-run-name "deepedit_compute_match_${arm}_${EXPERIMENT_ID}" \
    "global_batch_size=$batch" \
    "run_name=deepedit_compute_match_${arm}_${EXPERIMENT_ID}" \
    "++disable_compile=true" \
    "optimizer=muon" \
    "lr=0.0001" \
    "muon_lr=0.002" \
    "muon_momentum=0.95" \
    "lr_warmup_steps=0" \
    "lr_min_ratio=1.0" \
    "save_optimizer_state=false" \
    "seed=0"
  mkdir -p "$arm_root/reports" "$arm_root/milestones"
  cp "$arm_root/finetune_report.json" \
    "$arm_root/reports/finetune_report_step_${target}.json"
  cp "$arm_root/training_state_step_${target}.pt" \
    "$arm_root/milestones/training_state_step_${target}.pt"

  for view in ema live; do
    if [[ "$view" == ema ]]; then
      checkpoint="$arm_root/step_$target"
      eval_root="$arm_root/eval_compute_match_step_$target"
    else
      checkpoint="$arm_root/training_state_step_$target.pt"
      eval_root="$arm_root/eval_live_compute_match_step_$target"
    fi
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$config" \
      --checkpoint "$checkpoint" \
      --output-dir "$eval_root" \
      --step "$target" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
      "++disable_compile=true"
  done
done
