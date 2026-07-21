#!/usr/bin/env bash
set -euo pipefail

# Hand the GH200 from the untied 1024x4 scaling cell to the identity-preserving
# pretrained 768x4 support-diffmap transfer. The required metric and done
# marker prevent a crashed scaling run from silently releasing the next arm.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
WAIT_SESSION="${DRM_WAIT_TMUX_SESSION:-drm_support_w1024_c4_scaling}"
SCALING_GROUP="${DRM_SCALING_GROUP:-drm_support_scaling_20kpre_20kttt_airv1000_20260719}"
SCALING_ROOT="$REMOTE_BASE/runs/$SCALING_GROUP"
REQUIRED_METRICS="$SCALING_ROOT/w1024_c4/eval/step_20000/metrics.json"
REQUIRED_DONE="$SCALING_ROOT/claims/w1024_c4/done"
DIFFMAP_GROUP="${DRM_DIFFMAP_GROUP:-drm_tied_scaling_then_diffmap_20kpre_20kttt_airv1000_20260720}"
QUEUE_LOG="$REMOTE_BASE/runs/$DIFFMAP_GROUP/diffmap_after_w1024_c4_queue.log"
POLL_SECONDS="${DRM_WAIT_POLL_SECONDS:-30}"

mkdir -p "$(dirname "$QUEUE_LOG")"
exec > >(tee -a "$QUEUE_LOG") 2>&1

echo "[diffmap-wait] $(date -Is) waiting for session=$WAIT_SESSION"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

if [[ ! -s "$REQUIRED_METRICS" || ! -f "$REQUIRED_DONE" ]]; then
  echo "[diffmap-wait] 1024x4 stopped without validated completion" >&2
  echo "[diffmap-wait] metrics=$REQUIRED_METRICS done=$REQUIRED_DONE" >&2
  exit 1
fi

"${PYTHON_BIN:-python3}" - "$REQUIRED_METRICS" <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
):
    assert math.isfinite(float(payload["metrics"][key]))
PY

echo "[diffmap-wait] $(date -Is) validated 1024x4 completion"
while true; do
  used="$({ nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits || true; } \
    | awk '{sum += $1} END {print sum+0}')"
  if (( used <= 2048 )); then
    break
  fi
  sleep "$POLL_SECONDS"
done

if [[ -f "$REMOTE_BASE/secrets.env" ]]; then
  set -a
  # shellcheck disable=SC1090,SC1091
  source "$REMOTE_BASE/secrets.env"
  set +a
fi

echo "[diffmap-wait] $(date -Is) launching diffmap_w768_c4"
cd "$ROOT_DIR"
exec env \
  DRM_ARM_ORDER=diffmap_w768_c4 \
  DRM_GROUP_ID="$DIFFMAP_GROUP" \
  bash "$ROOT_DIR/scripts/queue_tied_scaling_then_diffmap.sh"
