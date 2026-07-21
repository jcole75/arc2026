#!/usr/bin/env bash
set -euo pipefail

# Hold the completed GH200 matrix weights fixed and vary only the number of
# scratch recurrences executed inside each of the 16 AIRV denoising steps.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_ttt20k_20260720}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_gh200_w512_inference_recurrence_airv32_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
INFERENCE_RECURRENCES="${DRM_INFERENCE_RECURRENCES:-1 2 3 4 6 8 12}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"

mkdir -p "$GROUP_ROOT"
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

source_checkpoint() {
  local trained_cycles="$1"
  echo "$SOURCE_ROOT/w512_c${trained_cycles}/step_20000"
}

validate_source() {
  local checkpoint="$1" trained_cycles="$2"
  "$PYTHON_BIN" - "$checkpoint" "$trained_cycles" <<'PY'
from pathlib import Path
import sys
import torch

path, trained_cycles = sys.argv[1:]
payload = torch.load(path, map_location="cpu", weights_only=False)
assert payload["stage"] == "full_weight_ttt"
assert int(payload["step"]) == 20000
assert int(payload["total_steps"]) == 20000
config = payload["config"]
assert int(config["arch"]["hidden_size"]) == 512
assert int(config["arch"]["L_cycles"]) == int(trained_cycles)
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
assert bool(config["support_context"]) is True
assert Path(path).is_file()
PY
}

validate_metrics() {
  local metrics="$1" checkpoint="$2"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$checkpoint" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
metrics = payload["metrics"]
for key in (
    "ARC/arc1_easy/pass@1",
    "ARC/arc1_easy/pass@2",
    "ARC/arc1_easy/pass@5",
    "ARC/arc1_easy/pass@10",
    "ARC/arc1_easy/pass@32",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

write_summary() {
  "$PYTHON_BIN" - "$GROUP_ROOT" "$SOURCE_ROOT" "$INFERENCE_RECURRENCES" \
    "$EVAL_BATCH_SIZE" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
source_root = Path(sys.argv[2])
recurrences = [int(value) for value in sys.argv[3].split()]
batch = int(sys.argv[4])
rows = []
for trained_cycles in (2, 4):
    checkpoint = source_root / f"w512_c{trained_cycles}" / "step_20000"
    for inference_cycles in recurrences:
        path = (
            root
            / f"trained_c{trained_cycles}"
            / f"inference_c{inference_cycles}"
            / "step_20000"
            / "metrics.json"
        )
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        rows.append(
            {
                "trained_recurrences": trained_cycles,
                "inference_recurrences": inference_cycles,
                "checkpoint": str(checkpoint),
                "metrics_path": str(path),
                "pass@1": metrics["ARC/arc1_easy/pass@1"],
                "pass@2": metrics["ARC/arc1_easy/pass@2"],
                "pass@5": metrics["ARC/arc1_easy/pass@5"],
                "pass@10": metrics["ARC/arc1_easy/pass@10"],
                "pass@32": metrics["ARC/arc1_easy/pass@32"],
                "dense_accuracy": metrics["all"]["accuracy"],
                "lm_loss": metrics["all"]["lm_loss"],
                "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
                "peak_allocated_gib": payload["benchmark"][
                    "cuda_peak_allocated_gib"
                ],
            }
        )
summary = {
    "group_id": root.name,
    "protocol": {
        "source_pretraining_steps": 20000,
        "source_ttt_steps": 20000,
        "airv_views": 32,
        "denoising_steps": 16,
        "inference_batch": batch,
        "dataset": "arc1_easy24_aug32",
        "inference_recurrence_grid": recurrences,
    },
    "rows": rows,
}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, root / "summary.json")
PY
}

run_evaluation() {
  local trained_cycles="$1" inference_cycles="$2"
  local checkpoint output_dir metrics
  checkpoint="$(source_checkpoint "$trained_cycles")"
  output_dir="$GROUP_ROOT/trained_c${trained_cycles}/inference_c${inference_cycles}"
  metrics="$output_dir/step_20000/metrics.json"

  if validate_metrics "$metrics" "$checkpoint"; then
    echo "[recurrence-sweep] trained_c=$trained_cycles inference_c=$inference_cycles already complete"
    return
  fi

  mkdir -p "$output_dir"
  echo "[recurrence-sweep] trained_c=$trained_cycles inference_c=$inference_cycles AIRV-32 batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/trained_c${trained_cycles}_inference_c${inference_cycles}" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name cfg_local_arc1_easy_support_eval \
      --checkpoint "$checkpoint" \
      --output-dir "$output_dir" \
      "arch.L_cycles=$inference_cycles" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics" "$checkpoint"
  write_summary
}

for trained_cycles in 2 4; do
  checkpoint="$(source_checkpoint "$trained_cycles")"
  validate_source "$checkpoint" "$trained_cycles"
done

echo "[recurrence-sweep] trained_models=c2,c4 inference_grid=$INFERENCE_RECURRENCES"
echo "[recurrence-sweep] weights=fixed AIRV_views=32 denoising_steps=16 batch=$EVAL_BATCH_SIZE"
write_summary
for trained_cycles in 2 4; do
  for inference_cycles in $INFERENCE_RECURRENCES; do
    run_evaluation "$trained_cycles" "$inference_cycles"
  done
done
touch "$GROUP_ROOT/done"
echo "[recurrence-sweep] complete summary=$GROUP_ROOT/summary.json"
