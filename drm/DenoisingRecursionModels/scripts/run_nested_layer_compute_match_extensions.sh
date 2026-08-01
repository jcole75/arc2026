#!/usr/bin/env bash
set -euo pipefail

# Extend the 30-call phase-pair control to the measured cumulative wall-clock
# budgets of the 45-call and 60-call nested per-layer recurrence arms. The
# extension is skipped when a candidate is within three percent of control.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_NESTED_SOURCE_CHECKPOINT:?missing source checkpoint}"
DATA_PATH="${DRM_NESTED_DATA_PATH:?missing data path}"
OUTPUT_ROOT="${DRM_NESTED_OUTPUT_ROOT:?missing output root}"
EXPERIMENT_ID="${DRM_NESTED_EXPERIMENT_ID:?missing experiment id}"
EVAL_BATCH="${DRM_NESTED_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_NESTED_WANDB_MODE:-online}"
RUN_ROOT="$OUTPUT_ROOT/mechanics/$EXPERIMENT_ID"
PLAN="$OUTPUT_ROOT/compute_match_${EXPERIMENT_ID}.json"

"$PYTHON_BIN" - "$RUN_ROOT" "$PLAN" <<'PY'
import json
import math
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
control = "deep_phase"
candidates = (
    "deep_phase_micro_last2",
    "deep_phase_micro_all2",
)


def invocation(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    adaptation = report["adaptation"]
    start = int(adaptation.get("fresh_stage_initial_step", 0))
    stop = int(adaptation["optimizer_steps"])
    seconds = float(report["timing_window"]["seconds"])
    seconds -= sum(
        float(item["save_seconds"])
        for item in adaptation["recovery_snapshots"]
        if start < int(item["optimizer_step"]) < stop
    )
    return stop - start, seconds


totals = {}
recent_rates = {}
for arm in (control, *candidates):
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
for candidate in candidates:
    if totals[candidate] <= 1.03 * totals[control]:
        continue
    deficit = totals[candidate] - totals[control]
    extra_steps = int(math.floor(deficit / recent_rates[control] + 0.5))
    extensions.append(
        {
            "arm": control,
            "reference_arm": candidate,
            "target_step": 4000 + max(extra_steps, 1),
            "source_total_seconds": totals[control],
            "reference_total_seconds": totals[candidate],
            "control_recent_seconds_per_step": recent_rates[control],
        }
    )
extensions.sort(key=lambda item: item["target_step"])
payload = {
    "schema_version": 1,
    "threshold_fraction": 0.03,
    "matching_rule": (
        "extend_control_by_round_half_up_of_wallclock_deficit_over_recent_rate"
    ),
    "totals_through_step_4000": totals,
    "recent_seconds_per_step": recent_rates,
    "extensions": extensions,
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text(encoding="utf-8") != serialized:
    raise SystemExit(f"immutable compute-match plan mismatch: {output}")
output.write_text(serialized, encoding="utf-8")
print(serialized, end="")
PY

mapfile -t extensions < <(
  "$PYTHON_BIN" - "$PLAN" <<'PY'
import json
import sys
for item in json.load(open(sys.argv[1], encoding="utf-8"))["extensions"]:
    print(f"{item['reference_arm']}\t{item['target_step']}")
PY
)
if (( ${#extensions[@]} == 0 )); then
  echo "[compute-match] nested arms are within three percent of control"
  exit 0
fi

batch="${EXPERIMENT_ID#arc1easy24_b}"
batch="${batch%%_*}"
arm="deep_phase"
config="cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval"
arm_root="$RUN_ROOT/$arm"
for extension in "${extensions[@]}"; do
  IFS=$'\t' read -r reference target <<<"$extension"
  echo "[compute-match] extend control=$arm to=$target reference=$reference"
  # The wall-clock-matched targets are intentionally not aligned to the
  # mechanics run's 250-step recovery cadence. Save at the exact target so the
  # live-weight evaluation has a matching optimizer-bearing state.
  "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
    --config-name "$config" \
    --checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output-dir "$arm_root" \
    --adapt-epochs 25000 \
    --max-steps "$target" \
    --checkpoint-every "$target" \
    --recovery-keep 6 \
    --resume \
    --wandb-mode "$WANDB_MODE" \
    --wandb-run-name "nested_compute_match_${reference}_${EXPERIMENT_ID}" \
    "global_batch_size=$batch" \
    "run_name=nested_compute_match_${reference}_${EXPERIMENT_ID}" \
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
  final_state="$arm_root/training_state_step_${target}.pt"
  if [[ ! -f "$final_state" ]]; then
    echo "missing exact compute-match training state: $final_state" >&2
    exit 1
  fi
  cp "$final_state" \
    "$arm_root/milestones/training_state_step_${target}.pt"

  for view in ema live; do
    if [[ "$view" == ema ]]; then
      checkpoint="$arm_root/step_$target"
      eval_root="$arm_root/eval_compute_match_${reference}_step_$target"
    else
      checkpoint="$arm_root/training_state_step_$target.pt"
      eval_root="$arm_root/eval_live_compute_match_${reference}_step_$target"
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

"$PYTHON_BIN" - "$RUN_ROOT" "$PLAN" "$OUTPUT_ROOT/compute_match_summary.json" <<'PY'
import json
from pathlib import Path
import sys

root, plan_path, output = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
rows = []
for extension in plan["extensions"]:
    reference = extension["reference_arm"]
    target = int(extension["target_step"])
    for view, directory in (
        ("ema", f"eval_compute_match_{reference}_step_{target}"),
        ("live", f"eval_live_compute_match_{reference}_step_{target}"),
    ):
        path = root / "deep_phase" / directory / f"step_{target}" / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        rows.append(
            {
                **extension,
                "weight_view": view,
                "accuracy": float(metrics["all"]["accuracy"]),
                "lm_loss": float(metrics["all"]["lm_loss"]),
                "pass_at_1": float(metrics["ARC/pass@1"]),
                "pass_at_2": float(metrics["ARC/pass@2"]),
                "pass_at_32": float(metrics["ARC/pass@32"]),
                "metrics_path": str(path),
            }
        )
payload = {
    "schema_version": 1,
    "plan": plan,
    "control_extensions": rows,
}
output.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
