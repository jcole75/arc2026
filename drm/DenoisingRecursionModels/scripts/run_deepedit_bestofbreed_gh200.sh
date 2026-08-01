#!/usr/bin/env bash
set -euo pipefail

# Compute-matched width-1024 DeepEdit 2x2 on ARC1 easy24.
#
# A: shared two-layer C4 dense
# B: four stored layers, alternating two-layer loop-phase pairs
# C: A + observed-transition-only edit prior
# D: B + observed-transition-only edit prior
#
# Every arm is exactly equal at step zero. A/C and B/D execute the same 30
# transformer layers per core forward; B/D merely untie alternating loop phases.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"

SOURCE_CHECKPOINT="${DRM_DEEPEDIT_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_DEEPEDIT_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_PATH="${DRM_DEEPEDIT_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_DEEPEDIT_OUTPUT_ROOT:-$REMOTE_BASE/runs/deepedit_w1024_phasepairs_arc1easy24_2x2_20260729}"
SPEED_TAG="${DRM_DEEPEDIT_SPEED_TAG:-gh200_v1}"
SPEED_ARMS="${DRM_DEEPEDIT_SPEED_ARMS:-deep_shared deep_phase}"
ALL_ARMS="${DRM_DEEPEDIT_ARMS:-deep_shared deep_phase deep_shared_edit deep_phase_edit}"
SPEED_BATCHES="${DRM_DEEPEDIT_SPEED_BATCHES:-128 160 192 224 256 288}"
STAGE1_STEPS="${DRM_DEEPEDIT_STAGE1_STEPS:-1000}"
STAGE2_STEPS="${DRM_DEEPEDIT_STAGE2_STEPS:-4000}"
EVAL_BATCH="${DRM_DEEPEDIT_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_DEEPEDIT_WANDB_MODE:-online}"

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
    echo "missing DeepEdit dependency: $required" >&2
    exit 1
  fi
done
actual_source_sha="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_source_sha" != "$SOURCE_SHA256" ]]; then
  echo "DeepEdit source SHA-256 mismatch: $actual_source_sha" >&2
  exit 1
fi

equivalence="$OUTPUT_ROOT/step0_equivalence.json"
if [[ ! -s "$equivalence" ]]; then
  "$PYTHON_BIN" scripts/verify_deepedit_equivalence.py \
    --checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output "$equivalence"
else
  "$PYTHON_BIN" - "$equivalence" "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" <<'PY'
import json
from pathlib import Path
import sys

path, checkpoint, digest = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
assert payload["status"] == "bitwise_equal"
assert Path(payload["checkpoint"]).resolve() == Path(checkpoint).resolve()
assert payload["checkpoint_sha256"] == digest
assert payload["layer_applications_per_core_forward"] == 30
assert len(payload["arms"]) == 4
PY
fi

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
  "DRM_MEMORY_ARMS=$SPEED_ARMS" \
  "DRM_MEMORY_BATCHES=$SPEED_BATCHES" \
  "DRM_MEMORY_SPEED_TAG=$SPEED_TAG" \
  "DRM_MEMORY_SPEED_WARMUP_STEPS=10" \
  "DRM_MEMORY_SPEED_STEPS=25" \
  "DRM_MEMORY_SPEED_TIMEOUT=2400" \
  "DRM_MEMORY_SPEED_WANDB_MODE=disabled" \
  "$HARNESS" speed

speed_summary="$OUTPUT_ROOT/speed/$SPEED_TAG/summary.tsv"
batch_selection="$OUTPUT_ROOT/batch_selection.json"
"$PYTHON_BIN" - "$speed_summary" "$batch_selection" "$SPEED_ARMS" <<'PY'
import csv
import json
import math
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
    headroom = float(row["headroom_fraction"])
    if headroom < 0.10:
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
    raise SystemExit("no common DeepEdit batch has at least 10% VRAM headroom")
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
    "DRM_MEMORY_ARMS=$ALL_ARMS" \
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

DRM_DEEPEDIT_EXPERIMENT_ID="$experiment_id" \
DRM_DEEPEDIT_SOURCE_CHECKPOINT="$SOURCE_CHECKPOINT" \
DRM_DEEPEDIT_DATA_PATH="$DATA_PATH" \
DRM_DEEPEDIT_OUTPUT_ROOT="$OUTPUT_ROOT" \
DRM_DEEPEDIT_EVAL_BATCH="$EVAL_BATCH" \
DRM_DEEPEDIT_WANDB_MODE="$WANDB_MODE" \
  "$ROOT_DIR/scripts/run_deepedit_compute_match_extensions.sh"

echo "[$(date -Is)] DeepEdit best-of-breed program complete"
