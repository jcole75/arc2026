#!/usr/bin/env bash
set -euo pipefail

# Non-GPU endpoint prefetch.  This overlaps the final treatment transfer with
# the local source AIRV run and the GH200 matched-control continuation.  The
# downloaded payload is validated under a temporary name and promoted with one
# atomic rename, so the evaluator can never observe a partial checkpoint.

REMOTE_HOST="${DRM_REMOTE_HOST:-ubuntu@192.222.50.245}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
REMOTE_RUN="$REMOTE_BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite"
REMOTE_CKPT_ROOT="$REMOTE_BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
MODEL_ROOT="${DRM_MODEL_ROOT:-$EXTERNAL/arc2026-models/drm/w2048_conjoint50k/input_denoising_lite}"
RUN_ROOT="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809}"
FINAL="$MODEL_ROOT/step_1650000"
STAGING="$MODEL_ROOT/.step_1650000.prefetch"
MANIFEST="$RUN_ROOT/provenance/pretrain_run_manifest.json"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
mkdir -p "$MODEL_ROOT" "$RUN_ROOT/provenance"
exec 9>"$RUN_ROOT/prefetch.lock"
flock -n 9 || { echo "another treatment-endpoint prefetch owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/prefetch.log") 2>&1

REMOTE_COMPLETE="$REMOTE_RUN/PRETRAIN_COMPLETE"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" \
  test -f "$REMOTE_COMPLETE"; do
  echo "[$(date -Is)] prefetch waiting for treatment PRETRAIN_COMPLETE"
  sleep 30
done

echo "[$(date -Is)] treatment endpoint available; starting atomic prefetch"
rsync -a --partial --append-verify --info=progress2 \
  "$REMOTE_HOST:$REMOTE_CKPT_ROOT/step_1650000" "$STAGING"
rsync -a --partial --append-verify \
  "$REMOTE_HOST:$REMOTE_RUN/run_manifest.json" "$MANIFEST"
rsync -a --partial --append-verify \
  "$REMOTE_HOST:$REMOTE_CKPT_ROOT/all_config.yaml" "$MODEL_ROOT/all_config.yaml"

python3 - "$STAGING" "$MANIFEST" <<'PY_VALIDATE'
import hashlib
import json
import sys
from pathlib import Path

checkpoint, manifest_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
digest = hashlib.sha256()
with checkpoint.open("rb") as handle:
    for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
        digest.update(chunk)
actual = digest.hexdigest()
assert manifest["arm"] == "input_denoising_lite"
assert manifest["start_step"] == 1_600_000
assert manifest["stop_step"] == 1_650_000
assert manifest["resume_step"] == 1_600_000
assert manifest["final_checkpoint_sha256"] == actual
print(f"validated treatment endpoint sha256={actual} bytes={checkpoint.stat().st_size}")
PY_VALIDATE

if test -s "$FINAL"; then
  staging_sha=$(sha256sum "$STAGING" | awk '{print $1}')
  final_sha=$(sha256sum "$FINAL" | awk '{print $1}')
  test "$staging_sha" = "$final_sha" || {
    echo "existing final checkpoint disagrees with validated prefetch" >&2
    exit 1
  }
  rm -f "$STAGING"
  echo "[$(date -Is)] existing final checkpoint already matches prefetch"
else
  mv "$STAGING" "$FINAL"
  echo "[$(date -Is)] atomically promoted validated treatment endpoint"
fi

touch "$RUN_ROOT/TREATMENT_ENDPOINT_PREFETCH_COMPLETE"
