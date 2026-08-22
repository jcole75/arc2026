#!/usr/bin/env bash
set -euo pipefail

# Training-free tau/entropy-budget decoder screen. This runs only after the
# already-queued full source/treatment evaluation, so it cannot delay the
# primary conjoint result.  Random and historical confidence remasking are
# rerun under the identical ARC2 holdout30 AIRV-32 seed as matched controls.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809/LOCAL_EARLY_EVAL_COMPLETE}"
DATA="${DRM_EVAL_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug32}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
TREATMENT="${DRM_TREATMENT_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_conjoint50k/input_denoising_lite/step_1650000}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_tau_budget_decoder_screen_20260809}"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_airv32_eval
TREATMENT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc2_airv32_eval
EVAL_BATCH="${DRM_EVAL_BATCH:-192}"
EVAL_SEED=626262

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$DATA/eval_suite_manifest.json" "$SOURCE" "$TREATMENT"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

mkdir -p "$RUN/evals" "$RUN/provenance" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another tau-budget screen owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for primary local conjoint full evaluation"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR"

wait_for_local_cuda() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -Eq '^[[:space:]]*[0-9]+'; do
    echo "[$(date -Is)] another local CUDA process is active; waiting"
    sleep 30
  done
}

"$PY" - "$DATA" "$SOURCE" "$TREATMENT" "$RUN/provenance/protocol.json" <<'PY_AUDIT'
import hashlib
import json
import sys
from pathlib import Path

data, source, treatment, output = map(Path, sys.argv[1:])
manifest = json.loads((data / "eval_suite_manifest.json").read_text())
assert manifest["version"] == "drm-arc2-checkpoint-eval-suite-v1"
assert manifest["seed"] == 626262
assert manifest["num_aug"] == 32
assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

record = {
    "protocol": "training-free tau and entropy-budget decoder screen",
    "selection_dataset": "ARC2 holdout30",
    "airv_views": 32,
    "eval_seed": 626262,
    "controls": ["random_remasking", "historical_confidence_remasking"],
    "tau_thresholds": [0.7, 0.8, 0.9],
    "tau_budget_multiplier": 1.0,
    "released_code_progress_floor_arm": "tau09_floor",
    "released_code_commit": "0c4960b612aeec5c536eef02b1a256c736d82208",
    "bacd_arm": {"lower_threshold": 0.6, "upper_threshold": 0.9},
    "entropy_budget": 0.1,
    "entropy_temperature_schedule": [0.8, 0.4],
    "inference_steps": 16,
    "checkpoint_sha256": {
        "source": sha256(source),
        "input_denoising_lite": sha256(treatment),
    },
    "labels_used_for_decoder": False,
}
output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
print(json.dumps(record, indent=2, sort_keys=True))
PY_AUDIT

evaluate_one() {
  local checkpoint_label="$1" checkpoint="$2" step="$3" config="$4"
  local decoder="$5" confidence="$6" tau_enabled="$7" tau="$8" entropy_enabled="$9"
  local floor="${10}" bacd="${11}"
  local out="$RUN/evals/$checkpoint_label/$decoder"
  local metrics="$out/step_$step/metrics.json"
  if test ! -s "$metrics"; then
    wait_for_local_cuda
    mkdir -p "$out"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
        "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking="$confidence" \
        +arch.diffusion_inference_tau_budget="$tau_enabled" \
        +arch.diffusion_inference_tau_threshold="$tau" \
        +arch.diffusion_inference_tau_budget_multiplier=1.0 \
        +arch.diffusion_inference_tau_progress_floor="$floor" \
        +arch.diffusion_inference_bacd="$bacd" \
        +arch.diffusion_inference_bacd_lower_threshold=0.6 \
        +arch.diffusion_inference_bacd_upper_threshold=0.9 \
        +arch.diffusion_inference_entropy_budget="$entropy_enabled" \
        +arch.diffusion_inference_entropy_budget_value=0.1 \
        +arch.diffusion_inference_entropy_temperature_start=0.8 \
        +arch.diffusion_inference_entropy_temperature_end=0.4 \
        "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  test -s "$metrics"
}

for spec in \
  "random false false 0.9 false false false" \
  "confidence true false 0.9 false false false" \
  "tau07 false true 0.7 false false false" \
  "tau08 false true 0.8 false false false" \
  "tau09 false true 0.9 false false false" \
  "tau09_floor false true 0.9 false true false" \
  "bacd06_09 false false 0.9 false false true" \
  "entropy01 false false 0.9 true false false"; do
  read -r decoder confidence tau_enabled tau entropy_enabled floor bacd <<<"$spec"
  evaluate_one source "$SOURCE" 1600000 "$BASE_CONFIG" \
    "$decoder" "$confidence" "$tau_enabled" "$tau" "$entropy_enabled" "$floor" "$bacd"
done

for spec in \
  "random false false 0.9 false false false" \
  "confidence true false 0.9 false false false" \
  "tau07 false true 0.7 false false false" \
  "tau08 false true 0.8 false false false" \
  "tau09 false true 0.9 false false false" \
  "tau09_floor false true 0.9 false true false" \
  "bacd06_09 false false 0.9 false false true" \
  "entropy01 false false 0.9 true false false"; do
  read -r decoder confidence tau_enabled tau entropy_enabled floor bacd <<<"$spec"
  evaluate_one input_denoising_lite "$TREATMENT" 1650000 "$TREATMENT_CONFIG" \
    "$decoder" "$confidence" "$tau_enabled" "$tau" "$entropy_enabled" "$floor" "$bacd"
done

"$PY" scripts/summarize_tau_budget_decoder_screen.py "$RUN"

touch "$RUN/TAU_BUDGET_SCREEN_COMPLETE"
echo "[$(date -Is)] tau-budget decoder screen complete"
