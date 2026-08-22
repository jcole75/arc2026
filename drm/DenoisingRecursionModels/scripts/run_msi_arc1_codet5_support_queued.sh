#!/usr/bin/env bash
set -euo pipefail

# Wait-gated laptop launcher for the frozen CodeT5-small -> W512 DRM pilot.
# It only starts after the protected support-channel sweep has emitted its
# validated terminal summary and released the GPU.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-/home/jcole75/arc2026/drm/DenoisingRecursionModels/data/arc1_easy24_aug32}"
EXTERNAL_ROOT="${DRM_EXTERNAL_ROOT:-/mnt/d}"
MODEL_PATH="${DRM_CODET5_MODEL_PATH:-/mnt/d/arc2026-models/codet5_small}"
CURRENT_SESSION="${DRM_PREDECESSOR_SESSION:-drm_support_channels}"
CURRENT_SUMMARY="${DRM_PREDECESSOR_SUMMARY:-/mnt/d/arc2026-runs/local_arc1_easy_support_channels_ttt2k_airv32_seed42/results/summary.json}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_codet5_support_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$EXTERNAL_ROOT/arc2026-runs/$GROUP_ID}"
QUEUE_ROOT="$GROUP_ROOT/queue"
QUEUE_LOG="$QUEUE_ROOT/worker.log"

mkdir -p "$QUEUE_ROOT"
printf '%s\n' "$(date --iso-8601=seconds)" >"$QUEUE_ROOT/QUEUED"
exec >>"$QUEUE_LOG" 2>&1

echo "[codet5-queue] waiting for tmux session=$CURRENT_SESSION"
while tmux has-session -t "$CURRENT_SESSION" 2>/dev/null; do
  sleep 30
done

if ! "$PYTHON_BIN" - "$CURRENT_SUMMARY" <<'PY'
import json
from pathlib import Path
import sys

summary_path = Path(sys.argv[1])
summary = json.loads(summary_path.read_text(encoding="utf-8"))
rows = {row["arm"]: row for row in summary["rows"]}
assert {"control64", "se128"}.issubset(rows), rows.keys()
for arm in ("control64", "se128"):
    assert Path(rows[arm]["metrics_path"]).is_file(), rows[arm]["metrics_path"]
PY
then
  printf '%s\n' "$(date --iso-8601=seconds) predecessor summary invalid: $CURRENT_SUMMARY" >"$QUEUE_ROOT/BLOCKED"
  echo "[codet5-queue] predecessor did not complete successfully"
  exit 1
fi

if ! printf '%s  %s\n' \
  "b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62" \
  "$MODEL_PATH/model.safetensors" \
  "e2baea4c9bfcba335e7a684519d9501918a4df4afdd594c2d3e2eecfa7aee84b" \
  "$MODEL_PATH/tokenizer.json" | sha256sum --check --status
then
  printf '%s\n' "$(date --iso-8601=seconds) CodeT5 asset checksum mismatch: $MODEL_PATH" >"$QUEUE_ROOT/BLOCKED"
  echo "[codet5-queue] CodeT5 asset verification failed"
  exit 1
fi

busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$busy_processes" ]]; then
  printf '%s\n' "$(date --iso-8601=seconds) GPU remained busy: $busy_processes" >"$QUEUE_ROOT/BLOCKED"
  echo "[codet5-queue] GPU was not released by predecessor"
  exit 1
fi

printf '%s\n' "$(date --iso-8601=seconds)" >"$QUEUE_ROOT/STARTED"
echo "[codet5-queue] predecessor complete; starting CodeT5 hybrid"
if env \
  ROOT_DIR="$ROOT_DIR" \
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_EVAL_DATA_PATH="$DATA_PATH" \
  DRM_EXTERNAL_ROOT="$EXTERNAL_ROOT" \
  DRM_CODET5_MODEL_PATH="$MODEL_PATH" \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_WORKER_LOG="$GROUP_ROOT/worker.log" \
  bash "$ROOT_DIR/scripts/run_local_arc1_codet5_support.sh"
then
  metrics="$GROUP_ROOT/results/codet5_frozen/step_2000/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    printf '%s\n' "$(date --iso-8601=seconds) missing metrics: $metrics" >"$QUEUE_ROOT/FAILED"
    exit 1
  fi
  printf '%s\n' "$(date --iso-8601=seconds) metrics=$metrics" >"$QUEUE_ROOT/COMPLETE"
  echo "[codet5-queue] complete metrics=$metrics"
else
  status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$QUEUE_ROOT/FAILED"
  exit "$status"
fi
