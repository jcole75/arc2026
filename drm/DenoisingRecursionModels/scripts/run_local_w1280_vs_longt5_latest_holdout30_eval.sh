#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
PLAIN="${DRM_W1280_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
LONG="${DRM_LONGT5_DRM_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_longt5_step1650000_20260820/step_1650000}"
LONGT5="${DRM_LONGT5_MODEL_PATH:-$EXT/arc2026-models/longt5_large_layerdo_gcs_20260816}"
DATA="${DRM_EVAL_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug32}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_vs_longt5_step1650k_holdout30_20260820}"
SEED="${DRM_EVAL_SEED:-20260820}"
BATCH_CANDIDATES="${DRM_EVAL_BATCH_CANDIDATES:-128 64 32 16 8 4}"
EVAL_ARMS="${DRM_EVAL_ARMS:-plain longt5}"
PLAIN_SHA256=d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00
LONG_SHA256=defbf77c136e25d28f24f2e4691618a6bd0526e73d4c96144de349b0fe9e1a0b
LONGT5_SHA256=75e4848a4882d4770524e58f6bb6d58fbd6dae422212d9b877359bab3d35a474

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY"
test -s "$DATA/test/dataset.json"
if [[ " $EVAL_ARMS " == *" plain "* ]]; then
  test -s "$PLAIN"
  printf '%s  %s\n' "$PLAIN_SHA256" "$PLAIN" | sha256sum --check --status
fi
if [[ " $EVAL_ARMS " == *" longt5 "* ]]; then
  test -s "$LONG"
  test -s "$LONGT5/model.safetensors"
  printf '%s  %s\n' "$LONG_SHA256" "$LONG" | sha256sum --check --status
  printf '%s  %s\n' "$LONGT5_SHA256" "$LONGT5/model.safetensors" | sha256sum --check --status
fi

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "local GPU is busy: $busy" >&2; exit 1; }

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled USE_TF=0 TRANSFORMERS_NO_TF=1 DISABLE_COMPILE=1
export HF_HOME="$EXT/arc2026-cache/huggingface"
export HF_HUB_CACHE="$EXT/arc2026-cache/huggingface/hub"
export TRANSFORMERS_CACHE="$EXT/arc2026-cache/huggingface/transformers"
export TORCH_HOME="$EXT/arc2026-cache/torch"
export WANDB_DIR="$EXT/arc2026-cache/wandb"

run_sized_eval() {
  local arm="$1" checkpoint="$2" step="$3" config="$4"
  shift 4
  local batch attempt output status
  if [[ -s "$RUN/$arm/selected_batch.txt" && -s "$RUN/$arm/metrics_path.txt" ]]; then
    output="$(<"$RUN/$arm/metrics_path.txt")"
    if [[ -s "$output" ]]; then
      echo "[$(date --iso-8601=seconds)] arm=$arm already complete metrics=$output"
      return 0
    fi
  fi
  for batch in $BATCH_CANDIDATES; do
    attempt="$RUN/$arm/batch${batch}"
    output="$attempt/results"
    mkdir -p "$attempt"
    echo "[$(date --iso-8601=seconds)] arm=$arm sizing_batch=$batch"
    set +e
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$config" \
      --checkpoint "$checkpoint" \
      --output-dir "$output" \
      --step "$step" \
      global_batch_size="$batch" \
      "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" \
      eval_seed="$SEED" "$@" \
      2>&1 | tee "$attempt/eval.log"
    status="${PIPESTATUS[0]}"
    set -e
    if (( status == 0 )); then
      printf '%s\n' "$batch" >"$RUN/$arm/selected_batch.txt"
      printf '%s\n' "$output/step_$step/metrics.json" >"$RUN/$arm/metrics_path.txt"
      return 0
    fi
    if ! grep -Eqi 'CUDA out of memory|torch\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$attempt/eval.log"; then
      echo "arm=$arm failed for a reason other than a sizing OOM" >&2
      return "$status"
    fi
    echo "[$(date --iso-8601=seconds)] arm=$arm batch=$batch OOM; trying smaller batch"
  done
  echo "arm=$arm exhausted batch candidates" >&2
  return 1
}

if [[ " $EVAL_ARMS " == *" plain "* ]]; then
  run_sized_eval \
    w1280_plain "$PLAIN" 1600000 \
    cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
fi

if [[ " $EVAL_ARMS " == *" longt5 "* ]]; then
  run_sized_eval \
    w1280_longt5 "$LONG" 1650000 \
    cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30 \
    "arch.support_codet5_model_path=$LONGT5" \
    arch.support_codet5_encoder_microbatch_size=16
fi

if [[ ! -s "$RUN/w1280_plain/metrics_path.txt" || ! -s "$RUN/w1280_longt5/metrics_path.txt" ]]; then
  echo "[$(date --iso-8601=seconds)] requested arms complete; comparison awaits the other arm"
  rm -f "$RUN/FAILED"
  trap - ERR
  exit 0
fi

"$PY" - "$RUN" "$PLAIN" "$LONG" "$LONGT5" "$DATA" "$SEED" "$BATCH_CANDIDATES" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

run, plain, long, model, data = map(Path, sys.argv[1:6])
seed = int(sys.argv[6])
batch_candidates = [int(value) for value in sys.argv[7].split()]

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def metric(metrics: dict, suffix: str) -> float:
    preferred = f"ARC/arc2_holdout30{suffix}"
    if preferred in metrics:
        return float(metrics[preferred])
    matches = [float(value) for key, value in metrics.items() if key.startswith("ARC/") and key.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one ARC metric ending {suffix!r}, found {len(matches)}")
    return matches[0]

rows = []
for arm, checkpoint, step in (
    ("w1280_plain", plain, 1600000),
    ("w1280_longt5", long, 1650000),
):
    batch = int((run / arm / "selected_batch.txt").read_text())
    metrics_path = Path((run / arm / "metrics_path.txt").read_text().strip())
    payload = json.loads(metrics_path.read_text())
    metrics = payload["metrics"]
    rows.append({
        "arm": arm,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "step": step,
        "selected_batch_size": batch,
        "pass_at_1": metric(metrics, "/pass@1"),
        "pass_at_2": metric(metrics, "/pass@2"),
        "pass_at_5": metric(metrics, "/pass@5"),
        "pass_at_10": metric(metrics, "/pass@10"),
        "pass_at_32": metric(metrics, "/pass@32"),
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
        "evaluation_seconds": float(payload["benchmark"]["evaluation_seconds"]),
        "metrics_path": str(metrics_path),
    })

summary = {
    "format_version": 1,
    "status": "complete",
    "protocol": {
        "dataset": str(data),
        "dataset_role": "ARC2 holdout30 evaluation-only",
        "airv_views": 32,
        "eval_seed": seed,
        "batch_candidates": batch_candidates,
        "longt5_model": str(model),
        "longt5_model_sha256": sha256(model / "model.safetensors"),
        "adaptation_steps": 0,
    },
    "rows": rows,
}
temporary = run / f"summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, run / "summary.json")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

touch "$RUN/COMPLETE"
rm -f "$RUN/FAILED"
trap - ERR
echo "[$(date --iso-8601=seconds)] complete summary=$RUN/summary.json"
