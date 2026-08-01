#!/usr/bin/env bash
set -euo pipefail

# Gated recurrence-grammar screen.
#
# Stage A: easy24 speed + 1k live/EMA screen of three new geometries, each
# without/with the observed-only edit prior.
# Stage B: disjoint harder next24 confirmation through exact-resume 1k/4k for
# shared/shared-edit plus the two promoted geometry pairs.
#
# Every geometry executes 30 physical transformer-layer applications/core:
#   reversive:  (01) -> (10) -> (01) -> (10) -> WRITE:(01)
#   staggered:  0 -> (01) -> 1 -> 0 -> (01) -> 1 -> WRITE:(01)
#   permutative:(01) -> (12) -> (02) -> (12) -> WRITE:(01)

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"

SOURCE_CHECKPOINT="${DRM_GRAMMAR_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_GRAMMAR_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
EASY_DATA="${DRM_GRAMMAR_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_GRAMMAR_HARD_DATA:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
OUTPUT_ROOT="${DRM_GRAMMAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/recurrence_grammar_next24_w1024_20260730}"
SPEED_BATCHES="${DRM_GRAMMAR_SPEED_BATCHES:-64 96 128 160 192}"
EVAL_BATCH="${DRM_GRAMMAR_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_GRAMMAR_WANDB_MODE:-online}"

EASY_ARMS="reversive_pairs reversive_pairs_edit staggered_single_pair staggered_single_pair_edit permutative3_pairs permutative3_pairs_edit"
EASY_ROOT="$OUTPUT_ROOT/easy24_screen"
HARD_ROOT="$OUTPUT_ROOT/next24_confirmation"
SPEED_TAG="gh200_v1"

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

for required in \
  "$PYTHON_BIN" \
  "$HARNESS" \
  "$SOURCE_CHECKPOINT" \
  "$EASY_DATA/train/dataset.json" \
  "$HARD_DATA/train/dataset.json"; do
  if [[ ! -e "$required" ]]; then
    echo "missing recurrence-grammar dependency: $required" >&2
    exit 1
  fi
done
actual_source_sha="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_source_sha" != "$SOURCE_SHA256" ]]; then
  echo "recurrence-grammar source SHA-256 mismatch: $actual_source_sha" >&2
  exit 1
fi

manifest="$OUTPUT_ROOT/architecture_manifest.json"
"$PYTHON_BIN" - "$ROOT_DIR" "$manifest" <<'PY'
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
specs = {
    "reversive_pairs": (
        "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_halt_detached_eval",
        "reversive_pairs", 2, 4, False,
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
    ),
    "reversive_pairs_edit": (
        "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_halt_detached_eval",
        "reversive_pairs", 2, 4, True,
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
    ),
    "staggered_single_pair": (
        "cfg_local_arc1_easy_support_w1024_c6_staggered_single_pair_halt_detached_eval",
        "staggered_single_pair", 2, 6, False,
        [[0], [0, 1], [1], [0], [0, 1], [1], [0, 1]],
    ),
    "staggered_single_pair_edit": (
        "cfg_local_arc1_easy_support_w1024_c6_staggered_single_pair_edit_observed_only_halt_detached_eval",
        "staggered_single_pair", 2, 6, True,
        [[0], [0, 1], [1], [0], [0, 1], [1], [0, 1]],
    ),
    "permutative3_pairs": (
        "cfg_local_arc1_easy_support_w1024_c4_permutative3_pairs_halt_detached_eval",
        "permutative_pairs", 3, 4, False,
        [[0, 1], [1, 2], [0, 2], [1, 2], [0, 1]],
    ),
    "permutative3_pairs_edit": (
        "cfg_local_arc1_easy_support_w1024_c4_permutative3_pairs_edit_observed_only_halt_detached_eval",
        "permutative_pairs", 3, 4, True,
        [[0, 1], [1, 2], [0, 2], [1, 2], [0, 1]],
    ),
}
arms = {}
with initialize_config_dir(
    config_dir=str((root / "configs").resolve()),
    version_base=None,
):
    for arm, (name, schedule, layers, cycles, edit, sequence) in specs.items():
        arch = compose(config_name=name).arch
        configured_edit = bool(
            OmegaConf.select(arch, "dense_edit_logit_prior", default=False)
        )
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3
        assert int(arch.L_layers) == layers
        assert int(arch.L_cycles) == cycles
        assert str(arch.recurrent_layer_schedule) == schedule
        assert configured_edit is edit
        calls = int(arch.H_cycles) * sum(len(indices) for indices in sequence)
        assert calls == 30
        arms[arm] = {
            "config_name": name,
            "schedule": schedule,
            "stored_layers": layers,
            "think_calls": cycles,
            "per_h_cycle_sequence_including_write": sequence,
            "layer_applications_per_core_forward": calls,
            "observed_only_edit_prior": edit,
        }
payload = {
    "schema_version": 1,
    "purpose": "gated_recurrence_grammar_easy24_to_disjoint_next24",
    "source_initialization": (
        "two-layer schedules load exactly; permutative layer2 clones source layer0"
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
  "DRM_OPTIMIZER=muon"
  "DRM_BASE_LR=0.0001"
  "DRM_MUON_LR=0.002"
  "DRM_MUON_MOMENTUM=0.95"
  "DRM_SEED=0"
)

env \
  "${common_environment[@]}" \
  "DRM_MEMORY_DATA_PATH=$EASY_DATA" \
  "DRM_MEMORY_OUTPUT_ROOT=$EASY_ROOT" \
  "DRM_MEMORY_ARMS=$EASY_ARMS" \
  "DRM_MEMORY_BATCHES=$SPEED_BATCHES" \
  "DRM_MEMORY_SPEED_TAG=$SPEED_TAG" \
  "DRM_MEMORY_SPEED_WARMUP_STEPS=10" \
  "DRM_MEMORY_SPEED_STEPS=25" \
  "DRM_MEMORY_SPEED_TIMEOUT=2400" \
  "DRM_MEMORY_SPEED_WANDB_MODE=disabled" \
  "$HARNESS" speed

speed_summary="$EASY_ROOT/speed/$SPEED_TAG/summary.tsv"
batch_selection="$OUTPUT_ROOT/batch_selection.json"
"$PYTHON_BIN" - "$speed_summary" "$batch_selection" "$EASY_ARMS" <<'PY'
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
common = sorted(
    batch
    for batch in {batch for _arm, batch in safe}
    if all((arm, batch) in safe for arm in arms)
)
if not common:
    raise SystemExit("no common grammar batch has >=10% VRAM headroom")
peaks = {
    arm: max(v for (a, _b), v in safe.items() if a == arm)
    for arm in arms
}
near_peak = [
    batch for batch in common
    if all(safe[(arm, batch)] >= 0.97 * peaks[arm] for arm in arms)
]
selected = max(near_peak) if near_peak else max(
    common,
    key=lambda batch: (
        min(safe[(arm, batch)] / peaks[arm] for arm in arms),
        batch,
    ),
)
selected_speeds = {arm: safe[(arm, selected)] for arm in arms}
payload = {
    "schema_version": 1,
    "selected_batch": selected,
    "minimum_headroom_fraction": 0.10,
    "common_safe_batches": common,
    "within_three_percent_of_own_peak": near_peak,
    "selected_examples_per_second": selected_speeds,
    "cross_arm_runtime_correction_required": (
        min(selected_speeds.values()) < 0.97 * max(selected_speeds.values())
    ),
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if selection_path.exists() and selection_path.read_text() != serialized:
    raise SystemExit(f"immutable batch selection mismatch: {selection_path}")
selection_path.write_text(serialized)
print(serialized, end="")
PY
selected_batch="$("$PYTHON_BIN" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' \
  "$batch_selection")"
easy_id="arc1easy24_b${selected_batch}_seed0_grammar_v1"

for phase in mechanics250 pilot1000; do
  env \
    "${common_environment[@]}" \
    "DRM_MEMORY_DATA_PATH=$EASY_DATA" \
    "DRM_MEMORY_OUTPUT_ROOT=$EASY_ROOT" \
    "DRM_MEMORY_ARMS=$EASY_ARMS" \
    "DRM_MEMORY_EXPERIMENT_ID=$easy_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$selected_batch" \
    "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=250" \
    "DRM_MEMORY_STAGE2_STEPS=1000" \
    "DRM_MEMORY_ADAPT_EPOCHS=15000" \
    "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" \
    "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" \
    "DRM_WANDB_MODE=$WANDB_MODE" \
    "$HARNESS" "$phase"
done

easy_summary="$EASY_ROOT/mechanics/$easy_id/summary.tsv"
promotion="$OUTPUT_ROOT/promotion.json"
"$PYTHON_BIN" - "$easy_summary" "$promotion" <<'PY'
import csv
import json
from pathlib import Path
import sys

summary = Path(sys.argv[1])
output = Path(sys.argv[2])
rows = [
    row for row in csv.DictReader(summary.open(), delimiter="\t")
    if int(row["step"]) == 1000 and row["weight_view"] == "live"
]
geometries = {
    "reversive_pairs": ("reversive_pairs", "reversive_pairs_edit"),
    "staggered_single_pair": (
        "staggered_single_pair", "staggered_single_pair_edit"
    ),
    "permutative3_pairs": ("permutative3_pairs", "permutative3_pairs_edit"),
}
by_arm = {row["arm"]: row for row in rows}
ranked = []
for geometry, arms in geometries.items():
    candidates = []
    for arm in arms:
        row = by_arm[arm]
        score = (
            float(row["pass_at_1"])
            + float(row["pass_at_2"])
            + float(row["pass_at_32"]),
            float(row["accuracy"]),
            -float(row["lm_loss"]),
            arm,
        )
        candidates.append((score, arm, row))
    best = max(candidates)
    ranked.append((best[0], geometry, best[1]))
ranked.sort(reverse=True)
selected = [geometry for _score, geometry, _arm in ranked[:2]]
payload = {
    "schema_version": 1,
    "selection_weight_view": "live",
    "selection_step": 1000,
    "geometry_score": (
        "best edit/no-edit arm lexicographic "
        "(pass@1+pass@2+pass@32, accuracy, -lm_loss)"
    ),
    "ranked_geometries": [
        {
            "geometry": geometry,
            "best_arm": best_arm,
            "score": list(score[:3]),
        }
        for score, geometry, best_arm in ranked
    ],
    "selected_geometries": selected,
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != serialized:
    raise SystemExit(f"immutable promotion mismatch: {output}")
output.write_text(serialized)
print(serialized, end="")
PY

selected_geometries="$("$PYTHON_BIN" -c \
  'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["selected_geometries"]))' \
  "$promotion")"
hard_arms="next_deep_shared next_deep_shared_edit"
for geometry in $selected_geometries; do
  hard_arms+=" next_${geometry} next_${geometry}_edit"
done
hard_id="arc1next24_b${selected_batch}_seed0_grammar_v1"

for phase in mechanics250 pilot1000; do
  env \
    "${common_environment[@]}" \
    "DRM_MEMORY_DATA_PATH=$HARD_DATA" \
    "DRM_MEMORY_OUTPUT_ROOT=$HARD_ROOT" \
    "DRM_MEMORY_ARMS=$hard_arms" \
    "DRM_MEMORY_EXPERIMENT_ID=$hard_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$selected_batch" \
    "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=1000" \
    "DRM_MEMORY_STAGE2_STEPS=4000" \
    "DRM_MEMORY_ADAPT_EPOCHS=25000" \
    "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" \
    "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" \
    "DRM_WANDB_MODE=$WANDB_MODE" \
    "$HARNESS" "$phase"
done

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] recurrence-grammar next24 program complete"
