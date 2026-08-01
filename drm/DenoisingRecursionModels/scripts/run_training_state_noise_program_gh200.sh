#!/usr/bin/env bash
set -euo pipefail

# Train-time recurrent-state perturbation on the compute-matched width-1024
# shared+edit model. Four arms differ only in Gaussian scratchpad noise applied
# immediately before every training core call. Evaluation is clean at 1k/4k,
# followed by matched K=4 noisy pools that separate training robustness from
# inference-only perturbation.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" && -x "$ROOT_DIR/../../.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/../../.venv/bin/python"
fi
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"
EVALUATOR="$ROOT_DIR/evaluate_checkpoint.py"
POOLER="$ROOT_DIR/scripts/summarize_pooled_arc_candidates.py"

SOURCE_CHECKPOINT="${DRM_TRAIN_NOISE_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_TRAIN_NOISE_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_PATH="${DRM_TRAIN_NOISE_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_TRAIN_NOISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/training_state_noise_w1024_arc1easy24_20260730}"
SPEED_TAG="${DRM_TRAIN_NOISE_SPEED_TAG:-gh200_v1}"
ARMS="deep_shared_edit deep_shared_edit_train_noise005 deep_shared_edit_train_noise010 deep_shared_edit_train_noise020"
SPEED_BATCHES="${DRM_TRAIN_NOISE_SPEED_BATCHES:-128 160 192}"
EVAL_SEEDS="${DRM_TRAIN_NOISE_EVAL_SEEDS:-1000 1001 1002 1003}"
EVAL_BATCH="${DRM_TRAIN_NOISE_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_TRAIN_NOISE_WANDB_MODE:-online}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

config_for_arm() {
  case "$1" in
    deep_shared_edit)
      echo cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval
      ;;
    deep_shared_edit_train_noise005)
      echo cfg_local_arc1_easy_support_w1024_c4_train_noise005_edit_observed_only_halt_detached_eval
      ;;
    deep_shared_edit_train_noise010)
      echo cfg_local_arc1_easy_support_w1024_c4_train_noise010_edit_observed_only_halt_detached_eval
      ;;
    deep_shared_edit_train_noise020)
      echo cfg_local_arc1_easy_support_w1024_c4_train_noise020_edit_observed_only_halt_detached_eval
      ;;
    *)
      echo "unknown train-noise arm: $1" >&2
      return 2
      ;;
  esac
}

sigma_for_arm() {
  case "$1" in
    deep_shared_edit) echo 0 ;;
    deep_shared_edit_train_noise005) echo 0.05 ;;
    deep_shared_edit_train_noise010) echo 0.10 ;;
    deep_shared_edit_train_noise020) echo 0.20 ;;
    *) return 2 ;;
  esac
}

preflight() {
  local config arm
  grep -Fq -- training_scratchpad_noise_std \
    "$ROOT_DIR/models/recursive_reasoning/rm.py" || {
      echo "training scratchpad-noise API is absent" >&2
      exit 1
    }
  "$PYTHON_BIN" - "$ROOT_DIR" $ARMS <<'PY'
from pathlib import Path
import sys
from hydra import compose, initialize_config_dir

root = Path(sys.argv[1])
arms = sys.argv[2:]
configs = {
    "deep_shared_edit": "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval",
    "deep_shared_edit_train_noise005": "cfg_local_arc1_easy_support_w1024_c4_train_noise005_edit_observed_only_halt_detached_eval",
    "deep_shared_edit_train_noise010": "cfg_local_arc1_easy_support_w1024_c4_train_noise010_edit_observed_only_halt_detached_eval",
    "deep_shared_edit_train_noise020": "cfg_local_arc1_easy_support_w1024_c4_train_noise020_edit_observed_only_halt_detached_eval",
}
expected = {
    "deep_shared_edit": 0.0,
    "deep_shared_edit_train_noise005": 0.05,
    "deep_shared_edit_train_noise010": 0.10,
    "deep_shared_edit_train_noise020": 0.20,
}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    for arm in arms:
        arch = compose(config_name=configs[arm]).arch
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3 and int(arch.L_cycles) == 4
        assert int(arch.L_layers) == 2
        assert bool(arch.dense_edit_logit_prior)
        assert str(arch.dense_edit_logit_prior_mode) == "observed_only_neutral"
        assert float(arch.training_scratchpad_noise_std) == expected[arm]
        assert float(arch.inference_scratchpad_noise_std) == 0.0
        assert int(arch.H_cycles) * (int(arch.L_cycles) + 1) * int(arch.L_layers) == 30
print("verified four train-noise configs at 30 calls/core")
PY
}

preflight
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[dry-run] train-noise program preflight complete; no artifacts or GPU work"
  exit 0
fi

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

for required in "$PYTHON_BIN" "$HARNESS" "$EVALUATOR" "$POOLER" \
  "$SOURCE_CHECKPOINT" "$DATA_PATH/train/dataset.json"; do
  [[ -e "$required" ]] || { echo "missing train-noise dependency: $required" >&2; exit 1; }
done
[[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo "train-noise source checkpoint SHA mismatch" >&2
  exit 1
}

"$PYTHON_BIN" - "$OUTPUT_ROOT/program_manifest.json" "$ROOT_DIR" \
  "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" "$DATA_PATH" "$ARMS" \
  "$EVAL_SEEDS" "${BASH_SOURCE[0]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

output, root, checkpoint, checkpoint_sha, data, arms, seeds, runner = sys.argv[1:]
root = Path(root)
paths = {
    "runner": Path(runner),
    "model": root / "models/recursive_reasoning/rm.py",
    "harness": root / "scripts/run_clockfilm_memory_architecture_screen.sh",
    "evaluator": root / "evaluate_checkpoint.py",
    "pooler": root / "scripts/summarize_pooled_arc_candidates.py",
}
payload = {
    "schema_version": 1,
    "purpose": "training-time recurrent scratchpad perturbation",
    "source_checkpoint": checkpoint,
    "source_checkpoint_sha256": checkpoint_sha,
    "data_root": data,
    "arms": arms.split(),
    "training_sigmas": [0.0, 0.05, 0.10, 0.20],
    "evaluation_seeds": [int(value) for value in seeds.split()],
    "calls_per_core": 30,
    "code_sha256": {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    },
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
path = Path(output)
if path.exists() and path.read_text() != text:
    raise SystemExit("immutable train-noise program manifest mismatch")
path.write_text(text)
PY

common_env=(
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

env "${common_env[@]}" \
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

summary, output = map(Path, sys.argv[1:3])
arms = sys.argv[3].split()
rows = list(csv.DictReader(summary.open(), delimiter="\t"))
safe = {
    (row["arm"], int(row["batch"])): float(row["examples_per_second"])
    for row in rows
    if row["status"] == "ok" and float(row["headroom_fraction"]) >= 0.10
}
common = sorted(
    batch for batch in {batch for _arm, batch in safe}
    if all((arm, batch) in safe for arm in arms)
)
if not common:
    raise SystemExit("no common train-noise batch with >=10% headroom")
peaks = {arm: max(safe[arm, batch] for batch in common) for arm in arms}
near = [
    batch for batch in common
    if all(safe[arm, batch] >= 0.97 * peaks[arm] for arm in arms)
]
selected = max(near) if near else max(
    common,
    key=lambda batch: (min(safe[arm, batch] / peaks[arm] for arm in arms), batch),
)
payload = {
    "schema_version": 1,
    "selected_batch": selected,
    "common_safe_batches": common,
    "within_three_percent_batches": near,
    "selected_examples_per_second": {
        arm: safe[arm, selected] for arm in arms
    },
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != text:
    raise SystemExit("immutable train-noise batch selection mismatch")
output.write_text(text)
PY

batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$batch_selection")"
experiment_id="arc1easy24_trainnoise_b${batch}_seed0_v1"
for phase in mechanics250 pilot1000; do
  env "${common_env[@]}" \
    "DRM_MEMORY_ARMS=$ARMS" \
    "DRM_MEMORY_EXPERIMENT_ID=$experiment_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$batch" \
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

mechanics="$OUTPUT_ROOT/mechanics/$experiment_id"
eval_one() {
  local arm="$1" checkpoint="$2" seed="$3" sigma="$4" output="$5"
  local config
  config="$(config_for_arm "$arm")"
  [[ -s "$output/step_4000/metrics.json" ]] && return
  [[ ! -e "$output" ]] || { echo "incomplete noisy eval namespace: $output" >&2; exit 1; }
  mkdir -p "$(dirname "$output")"
  "$PYTHON_BIN" "$EVALUATOR" \
    --config-name "$config" \
    --checkpoint "$checkpoint" \
    --output-dir "$output" \
    --step 4000 \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" \
    "eval_seed=$seed" \
    "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
    "arch.inference_scratchpad_noise_std=$sigma" \
    "++disable_compile=true" \
    >"$output.log" 2>&1
}

pool_condition() {
  local root="$1" output="$2" inputs=() seed
  for seed in $EVAL_SEEDS; do
    inputs+=(--input "seed_${seed}=$root/seed_$seed/step_4000/evaluators/ARC/candidate_diagnostics.json")
  done
  "$PYTHON_BIN" "$POOLER" "${inputs[@]}" --output "$output"
}

pool_root="$OUTPUT_ROOT/k4_matched_noise"
for sigma in 0 0.05 0.10 0.20; do
  condition="$pool_root/control_state_$sigma"
  checkpoint="$mechanics/deep_shared_edit/milestones/training_state_step_4000.pt"
  for seed in $EVAL_SEEDS; do
    eval_one deep_shared_edit "$checkpoint" "$seed" "$sigma" "$condition/seed_$seed"
  done
  pool_condition "$condition" "$condition/pooled.json"
done

for arm in deep_shared_edit_train_noise005 deep_shared_edit_train_noise010 deep_shared_edit_train_noise020; do
  sigma="$(sigma_for_arm "$arm")"
  condition="$pool_root/${arm}_state_$sigma"
  checkpoint="$mechanics/$arm/milestones/training_state_step_4000.pt"
  for seed in $EVAL_SEEDS; do
    eval_one "$arm" "$checkpoint" "$seed" "$sigma" "$condition/seed_$seed"
  done
  pool_condition "$condition" "$condition/pooled.json"
done

"$PYTHON_BIN" - "$pool_root" "$OUTPUT_ROOT/k4_summary.json" <<'PY'
import json
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
rows = {}
for path in sorted(root.glob("*/pooled.json")):
    rows[path.parent.name] = json.loads(path.read_text())["pass_metrics"]
payload = {
    "schema_version": 1,
    "comparison": (
        "For each nonzero sigma, compare the noise-trained model with the "
        "untrained control evaluated at the identical inference sigma."
    ),
    "conditions": rows,
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != text:
    raise SystemExit("immutable K=4 train-noise summary mismatch")
output.write_text(text)
PY

touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] training-state-noise program complete"
