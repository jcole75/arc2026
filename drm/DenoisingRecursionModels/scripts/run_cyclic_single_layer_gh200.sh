#!/usr/bin/env bash
set -euo pipefail

# Compute-matched width-1024 cyclic single-layer screen on ARC-1 easy24.
#
# The historical shared block executes two physical layers at each of four
# THINK calls plus WRITE:
#   3 H-cycles * (4 THINK + 1 WRITE) * 2 layers = 30 applications.
#
# The cyclic candidate stores four layers, executes one physical layer per
# recurrent call, and uses nine THINK calls plus WRITE:
#   3 H-cycles * (9 THINK + 1 WRITE) * 1 layer = 30 applications.
#
# Both geometries are crossed with the independently positive observed-only
# support edit prior. Every arm receives identical examples, optimizer
# settings, 1k/4k milestones, and live plus EMA AIRV-32 evaluation.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"

SOURCE_CHECKPOINT="${DRM_CYCLIC_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_CYCLIC_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_PATH="${DRM_CYCLIC_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_CYCLIC_OUTPUT_ROOT:-$REMOTE_BASE/runs/cyclic_single_layer_w1024_arc1easy24_20260730}"
SPEED_TAG="${DRM_CYCLIC_SPEED_TAG:-gh200_v1}"
ARMS="${DRM_CYCLIC_ARMS:-deep_shared deep_shared_edit cyclic_single cyclic_single_edit}"
SPEED_BATCHES="${DRM_CYCLIC_SPEED_BATCHES:-64 96 128 160 192}"
STAGE1_STEPS="${DRM_CYCLIC_STAGE1_STEPS:-1000}"
STAGE2_STEPS="${DRM_CYCLIC_STAGE2_STEPS:-4000}"
EVAL_BATCH="${DRM_CYCLIC_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_CYCLIC_WANDB_MODE:-online}"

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
    echo "missing cyclic-single dependency: $required" >&2
    exit 1
  fi
done
actual_source_sha="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_source_sha" != "$SOURCE_SHA256" ]]; then
  echo "cyclic-single source SHA-256 mismatch: $actual_source_sha" >&2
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
    "deep_shared": (
        "cfg_local_arc1_easy_support_w1024_c4_halt_detached_eval",
        "all",
        False,
        30,
    ),
    "deep_shared_edit": (
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval",
        "all",
        True,
        30,
    ),
    "cyclic_single": (
        "cfg_local_arc1_easy_support_w1024_cyclic4_c9_halt_detached_eval",
        "cyclic_single",
        False,
        30,
    ),
    "cyclic_single_edit": (
        "cfg_local_arc1_easy_support_w1024_cyclic4_c9_edit_observed_only_halt_detached_eval",
        "cyclic_single",
        True,
        30,
    ),
}
arms = {}
with initialize_config_dir(
    config_dir=str((root / "configs").resolve()),
    version_base=None,
):
    for arm, (config_name, schedule, edit, expected_calls) in specs.items():
        config = compose(config_name=config_name)
        arch = config.arch
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3
        assert str(arch.recurrent_layer_schedule) == schedule
        configured_edit = bool(
            OmegaConf.select(
                arch,
                "dense_edit_logit_prior",
                default=False,
            )
        )
        assert configured_edit is edit
        active_layers = 1 if schedule == "cyclic_single" else int(arch.L_layers)
        calls = (
            int(arch.H_cycles)
            * (int(arch.L_cycles) + 1)
            * active_layers
        )
        assert calls == expected_calls
        arms[arm] = {
            "config_name": config_name,
            "layer_applications_per_core_forward": calls,
            "resolved_arch": OmegaConf.to_container(arch, resolve=True),
        }
payload = {
    "schema_version": 1,
    "purpose": "fixed_30_application_cyclic_single_layer_factorial",
    "source_initialization": (
        "cyclically clone source layers 0/1 into target layers 0/1/2/3"
    ),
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
    safe[(row["arm"], int(row["batch"]))] = float(row["examples_per_second"])
common_batches = sorted(
    batch
    for batch in {batch for _arm, batch in safe}
    if all((arm, batch) in safe for arm in arms)
)
if not common_batches:
    raise SystemExit(
        "no common cyclic-single batch has at least 10% VRAM headroom"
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
if (
    selection_path.exists()
    and selection_path.read_text(encoding="utf-8") != serialized
):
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

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] cyclic single-layer program complete"
