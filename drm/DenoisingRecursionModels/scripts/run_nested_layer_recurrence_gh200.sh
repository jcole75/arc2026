#!/usr/bin/env bash
set -euo pipefail

# Third-axis recurrence screen on ARC-1 easy24.
#
# All arms retain the four THINK recurrences plus WRITE recurrence and the
# alternating phase-pair schedule:
#   control:     layer0, layer1                         30 calls/core
#   micro-last2: layer0, layer1, layer1                 45 calls/core
#   micro-all2:  layer0, layer0, layer1, layer1         60 calls/core
#
# The screen first selects one common batch with at least 10% VRAM headroom,
# then trains all arms through exact-resume 1k and 4k milestones with live and
# EMA AIRV-32. Finally, it extends the control to each candidate's measured
# cumulative wall-clock budget when the gap exceeds three percent.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"

SOURCE_CHECKPOINT="${DRM_NESTED_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_NESTED_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_PATH="${DRM_NESTED_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_NESTED_OUTPUT_ROOT:-$REMOTE_BASE/runs/nested_layer_recurrence_w1024_phasepairs_arc1easy24_20260729}"
SPEED_TAG="${DRM_NESTED_SPEED_TAG:-gh200_v1}"
ARMS="${DRM_NESTED_ARMS:-deep_phase deep_phase_micro_last2 deep_phase_micro_all2}"
SPEED_BATCHES="${DRM_NESTED_SPEED_BATCHES:-48 64 80 96 112 128 160}"
STAGE1_STEPS="${DRM_NESTED_STAGE1_STEPS:-1000}"
STAGE2_STEPS="${DRM_NESTED_STAGE2_STEPS:-4000}"
EVAL_BATCH="${DRM_NESTED_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_NESTED_WANDB_MODE:-online}"

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

for required in \
  "$PYTHON_BIN" \
  "$HARNESS" \
  "$SOURCE_CHECKPOINT" \
  "$DATA_PATH/train/dataset.json"; do
  if [[ ! -e "$required" ]]; then
    echo "missing nested-recurrence dependency: $required" >&2
    exit 1
  fi
done
actual_source_sha="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_source_sha" != "$SOURCE_SHA256" ]]; then
  echo "nested-recurrence source SHA-256 mismatch: $actual_source_sha" >&2
  exit 1
fi

architecture_manifest="$OUTPUT_ROOT/architecture_manifest.json"
"$PYTHON_BIN" - "$ROOT_DIR" "$architecture_manifest" <<'PY'
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
specs = {
    "deep_phase": (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval",
        1,
        "all",
        30,
    ),
    "deep_phase_micro_last2": (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_last2_halt_detached_eval",
        2,
        "last",
        45,
    ),
    "deep_phase_micro_all2": (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_all2_halt_detached_eval",
        2,
        "all",
        60,
    ),
}
arms = {}
with initialize_config_dir(
    config_dir=str((root / "configs").resolve()),
    version_base=None,
):
    for arm, (config_name, microcycles, scope, expected_calls) in specs.items():
        config = compose(config_name=config_name)
        arch = config.arch
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3
        assert int(arch.L_cycles) == 4
        assert int(arch.L_layers) == 4
        assert str(arch.recurrent_layer_schedule) == "alternating_pairs"
        assert int(arch.recurrent_layer_microcycles) == microcycles
        assert str(arch.recurrent_layer_microcycle_scope) == scope
        active_per_call = (
            2 * microcycles if scope == "all" else 1 + microcycles
        )
        calls = int(arch.H_cycles) * (int(arch.L_cycles) + 1) * active_per_call
        assert calls == expected_calls
        arms[arm] = {
            "config_name": config_name,
            "layer_microcycles": microcycles,
            "microcycle_scope": scope,
            "layer_applications_per_core_forward": calls,
            "resolved_arch": OmegaConf.to_container(arch, resolve=True),
        }
payload = {
    "schema_version": 1,
    "purpose": "nested_per_layer_recurrence_on_top_of_phase_pair_recurrence",
    "parameterization": "no_new_parameters_checkpoint_key_compatible",
    "arms": arms,
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text(encoding="utf-8") != serialized:
    raise SystemExit(f"immutable architecture manifest mismatch: {output}")
output.write_text(serialized, encoding="utf-8")
print(serialized, end="")
PY

common_environment=(
  "ROOT_DIR=$ROOT_DIR"
  "PYTHON_BIN=$PYTHON_BIN"
  "DRM_MEMORY_DENSE_SOURCE_CHECKPOINT=$SOURCE_CHECKPOINT"
  "DRM_MEMORY_DENSE_SOURCE_SHA256=$SOURCE_SHA256"
  "DRM_MEMORY_DATA_PATH=$DATA_PATH"
  "DRM_MEMORY_OUTPUT_ROOT=$OUTPUT_ROOT"
  "DRM_OPTIMIZER=muon"
  "DRM_BASE_LR=0.0001"
  "DRM_MUON_LR=0.002"
  "DRM_MUON_MOMENTUM=0.95"
  "DRM_SEED=0"
)

env \
  "${common_environment[@]}" \
  "DRM_MEMORY_ARMS=$ARMS" \
  "DRM_MEMORY_BATCHES=$SPEED_BATCHES" \
  "DRM_MEMORY_SPEED_TAG=$SPEED_TAG" \
  "DRM_MEMORY_SPEED_WARMUP_STEPS=10" \
  "DRM_MEMORY_SPEED_STEPS=25" \
  "DRM_MEMORY_SPEED_TIMEOUT=2400" \
  "DRM_MEMORY_SPEED_WANDB_MODE=disabled" \
  "$HARNESS" speed

speed_summary="$OUTPUT_ROOT/speed/$SPEED_TAG/summary.tsv"
batch_selection="$OUTPUT_ROOT/batch_selection.json"
"$PYTHON_BIN" - "$speed_summary" "$batch_selection" "$ARMS" <<'PY'
import csv
import json
from pathlib import Path
import sys

summary_path = Path(sys.argv[1])
selection_path = Path(sys.argv[2])
arms = sys.argv[3].split()
rows = list(csv.DictReader(summary_path.open(encoding="utf-8"), delimiter="\t"))
safe = {}
for row in rows:
    if row["status"] != "ok":
        continue
    if float(row["headroom_fraction"]) < 0.10:
        continue
    safe[(row["arm"], int(row["batch"]))] = float(
        row["examples_per_second"]
    )
common_batches = sorted(
    batch
    for batch in {batch for _arm, batch in safe}
    if all((arm, batch) in safe for arm in arms)
)
if not common_batches:
    raise SystemExit(
        "no common nested-recurrence batch has at least 10% VRAM headroom"
    )
arm_peaks = {
    arm: max(value for (row_arm, _batch), value in safe.items() if row_arm == arm)
    for arm in arms
}
within_three_percent = [
    batch
    for batch in common_batches
    if all(safe[(arm, batch)] >= 0.97 * arm_peaks[arm] for arm in arms)
]
if within_three_percent:
    selected = max(within_three_percent)
    rule = "largest_common_within_3pct_of_each_peak"
else:
    selected = max(
        common_batches,
        key=lambda batch: (
            min(safe[(arm, batch)] / arm_peaks[arm] for arm in arms),
            batch,
        ),
    )
    rule = "maximin_relative_throughput_fallback"
payload = {
    "schema_version": 1,
    "selected_batch": selected,
    "selection_rule": rule,
    "minimum_headroom_fraction": 0.10,
    "arms": arms,
    "common_safe_batches": common_batches,
    "within_three_percent_batches": within_three_percent,
    "arm_peak_examples_per_second": arm_peaks,
    "selected_examples_per_second": {
        arm: safe[(arm, selected)] for arm in arms
    },
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if selection_path.exists() and selection_path.read_text(encoding="utf-8") != serialized:
    raise SystemExit(f"immutable batch selection mismatch: {selection_path}")
selection_path.write_text(serialized, encoding="utf-8")
print(serialized, end="")
PY
selected_batch="$("$PYTHON_BIN" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' \
  "$batch_selection")"
experiment_id="arc1easy24_b${selected_batch}_seed0_v1"

for phase in mechanics250 pilot1000; do
  env \
    "${common_environment[@]}" \
    "DRM_MEMORY_ARMS=$ARMS" \
    "DRM_MEMORY_EXPERIMENT_ID=$experiment_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$selected_batch" \
    "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=$STAGE1_STEPS" \
    "DRM_MEMORY_STAGE2_STEPS=$STAGE2_STEPS" \
    "DRM_MEMORY_ADAPT_EPOCHS=25000" \
    "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" \
    "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" \
    "DRM_WANDB_MODE=$WANDB_MODE" \
    "$HARNESS" "$phase"
done

DRM_NESTED_EXPERIMENT_ID="$experiment_id" \
DRM_NESTED_SOURCE_CHECKPOINT="$SOURCE_CHECKPOINT" \
DRM_NESTED_DATA_PATH="$DATA_PATH" \
DRM_NESTED_OUTPUT_ROOT="$OUTPUT_ROOT" \
DRM_NESTED_EVAL_BATCH="$EVAL_BATCH" \
DRM_NESTED_WANDB_MODE="$WANDB_MODE" \
  "$ROOT_DIR/scripts/run_nested_layer_compute_match_extensions.sh"

echo "[$(date -Is)] nested per-layer recurrence program complete"
