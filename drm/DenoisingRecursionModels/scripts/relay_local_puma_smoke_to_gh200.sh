#!/usr/bin/env bash
set -euo pipefail

LOCAL_RUN="${DRM_LOCAL_PUMA_SMOKE_RUN:-/media/jcole75/8T/arc2026-runs/drm_w512_puma_pretraining_smoke_20260810}"
REMOTE_HOST="${DRM_REMOTE_HOST:-ubuntu@192.222.50.245}"
REMOTE_RUN="${DRM_REMOTE_PUMA_SMOKE_RUN:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w512_puma_pretraining_smoke_20260810}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"

mkdir -p "$LOCAL_RUN"
exec 9>"$LOCAL_RUN/relay.lock"
flock -n 9 || { echo "another PUMA smoke relay owns the lock"; exit 0; }
exec > >(tee -a "$LOCAL_RUN/relay.log") 2>&1

while ! test -f "$LOCAL_RUN/PUMA_GPU_SMOKE_COMPLETE"; do
  echo "[$(date -Is)] waiting for local PUMA GPU smoke"
  sleep 60
done

for path in "$LOCAL_RUN/checkpoints/step_4" \
  "$LOCAL_RUN/checkpoints/step_8" "$LOCAL_RUN/run.log"; do
  test -s "$path" || { echo "missing completed smoke artifact: $path" >&2; exit 1; }
done

"$PY" - "$LOCAL_RUN/smoke_attestation.json" \
  "$LOCAL_RUN/checkpoints/step_4" "$LOCAL_RUN/checkpoints/step_8" \
  "$LOCAL_RUN/run.log" <<'PY_ATTEST'
import hashlib, json, sys, time
from pathlib import Path

out, step4, step8, log = map(Path, sys.argv[1:])
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

out.write_text(json.dumps({
    "status": "complete",
    "gate": "two-stage optimizer/checkpoint/exact-buffer-resume GPU smoke",
    "step_4_sha256": sha(step4),
    "step_8_sha256": sha(step8),
    "run_log_sha256": sha(log),
    "attested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}, indent=2, sort_keys=True) + "\n")
PY_ATTEST

ssh -o BatchMode=yes -o ConnectTimeout=8 "$REMOTE_HOST" "mkdir -p '$REMOTE_RUN'"
rsync -az "$LOCAL_RUN/smoke_attestation.json" "$LOCAL_RUN/run.log" \
  "$REMOTE_HOST:$REMOTE_RUN/"
ssh -o BatchMode=yes -o ConnectTimeout=8 "$REMOTE_HOST" \
  "test -s '$REMOTE_RUN/smoke_attestation.json' && touch '$REMOTE_RUN/PUMA_GPU_SMOKE_COMPLETE'"

touch "$LOCAL_RUN/PUMA_GPU_SMOKE_RELAY_COMPLETE"
echo "[$(date -Is)] relayed validated PUMA smoke gate to $REMOTE_HOST:$REMOTE_RUN"
