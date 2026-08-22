#!/usr/bin/env bash
set -euo pipefail

# Capacity-only inference screen for the width-2048 post-TTT checkpoint.
# Every arm processes exactly 1,536 ordered views with 16 denoising calls per
# view. Evaluators are disabled: this benchmark selects only examples/second,
# never an ARC answer or model arm.

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_inference_batch_screen_20260810}"
SOURCE_RUN="${DRM_SOURCE_RUN:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
CHECKPOINT="${DRM_CHECKPOINT:-$SOURCE_RUN/ttt/matched_control/step_6250}"
CHECKPOINT_SHA256="${DRM_CHECKPOINT_SHA256:-5cacc9fc0d16321914c6f6276a6f291e62b87db8bea6c80a616f2054f6fdeea1}"
DATA="${DRM_DATA:-/lambda/nfs/east-3/arc2026-drm/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONFIG="${DRM_CONFIG:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval}"
STEP="${DRM_STEP:-6250}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"

test -x "$PY" || { echo "missing Python: $PY" >&2; exit 1; }
test -s "$CHECKPOINT" || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
echo "$CHECKPOINT_SHA256  $CHECKPOINT" | sha256sum -c -
test -s "$DATA/test_puzzles.json" || {
  echo "missing evaluation data: $DATA/test_puzzles.json" >&2
  exit 1
}

mkdir -p "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another inference batch screen owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

run_arm() {
  local batch="$1" batches="$2"
  local arm="batch${batch}"
  local out="$RUN/evals/$arm"
  local metrics="$out/step_${STEP}/metrics.json"
  if test -s "$metrics"; then
    echo "[$(date -Is)] reusing $arm"
    return
  fi
  if test -s "$out/FAILED.json"; then
    echo "[$(date -Is)] reusing recorded failure for $arm"
    return
  fi
  echo "[$(date -Is)] benchmarking $arm batches=$batches examples=$((batch * batches))"
  set +e
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step "$STEP" \
      global_batch_size="$batch" \
      "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking=false \
      max_eval_batches="$batches" \
      evaluators=[]
  local rc=$?
  set -e
  if test "$rc" -ne 0 || ! test -s "$metrics"; then
    mkdir -p "$out"
    "$PY" - "$out/FAILED.json" "$batch" "$batches" "$rc" <<'PY_FAILURE'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
path.write_text(json.dumps({
    "status": "failed",
    "batch_size": int(sys.argv[2]),
    "batches": int(sys.argv[3]),
    "return_code": int(sys.argv[4]),
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY_FAILURE
    echo "[$(date -Is)] capacity arm failed batch=$batch rc=$rc; continuing"
  fi
}

# Compute-matched at 1,536 views per arm. Include one point below the
# historical batch 192: the initial upward-only screen showed decreasing
# throughput at 256 and 384, so assuming that larger must be faster would not
# identify the actual local optimum.
run_arm 128 12
run_arm 192 8
run_arm 256 6
run_arm 384 4
run_arm 512 3
run_arm 768 2

"$PY" - "$RUN" "$STEP" <<'PY_SUMMARY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
step = int(sys.argv[2])
specs = ((128, 12), (192, 8), (256, 6), (384, 4), (512, 3), (768, 2))
rows = []
for batch, batches in specs:
    path = root / "evals" / f"batch{batch}" / f"step_{step}" / "metrics.json"
    failure_path = root / "evals" / f"batch{batch}" / "FAILED.json"
    if not path.is_file():
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
        rows.append({**failure, "processed_examples": 0})
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    benchmark = payload["benchmark"]
    seconds = float(benchmark["evaluation_seconds"])
    examples = batch * batches
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"invalid evaluation_seconds for batch {batch}: {seconds}")
    rows.append(
        {
            "batch_size": batch,
            "batches": batches,
            "processed_examples": examples,
            "denoising_steps_per_example": 16,
            "model_row_forward_calls": examples * 16,
            "evaluation_seconds": seconds,
            "examples_per_second": examples / seconds,
            "model_row_forward_calls_per_second": examples * 16 / seconds,
            "cuda_peak_allocated_gib": benchmark.get("cuda_peak_allocated_gib"),
            "cuda_peak_reserved_gib": benchmark.get("cuda_peak_reserved_gib"),
            "metrics_path": str(path),
        }
    )
completed = [row for row in rows if "examples_per_second" in row]
if not completed or not any(row["batch_size"] == 192 for row in completed):
    raise RuntimeError("the batch-192 reference arm did not complete")
winner = max(
    completed,
    key=lambda row: (row["examples_per_second"], -row["batch_size"]),
)
summary = {
    "schema_version": 1,
    "status": "complete",
    "purpose": "capacity-only throughput selection; no ARC evaluator or label-based selection",
    "checkpoint": str(payload["checkpoint"]),
    "checkpoint_step": step,
    "eval_seed": 20260808,
    "compute_matched_examples_per_arm": 1536,
    "rows": rows,
    "recommended_inference_batch": winner["batch_size"],
    "selection_metric": "examples_per_second",
}
(root / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN/INFERENCE_BATCH_SCREEN_COMPLETE"
echo "[$(date -Is)] inference batch screen complete"
