#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" && -x "$REMOTE_BASE/venv/bin/python" ]]; then
  PYTHON_BIN="$REMOTE_BASE/venv/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${DRM_SEED:-42}"
MEGA_FAMILIES="${DRM_MEGA_FAMILIES:-8000000}"
LOG_DIR="${DRM_BUILD_LOG_DIR:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721}"

NVARC_DIR="${DRM_NVARC_POOL:-$REMOTE_BASE/data/drm_pool_nvarc_v2_all_seed42}"
MEGA_DIR="${DRM_MEGA_POOL:-$REMOTE_BASE/data/drm_pool_arc_mega_8m_seed1039}"
ARCGEN_DIR="${DRM_ARCGEN_POOL:-$REMOTE_BASE/data/drm_pool_arc_gen_v2_all_seed2036}"

mkdir -p "$LOG_DIR" "$(dirname "$NVARC_DIR")"
exec > >(tee -a "$LOG_DIR/build.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$REMOTE_BASE/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE"
if [[ -z "${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}" ]]; then
  echo "Hugging Face token is unavailable for the private source repositories" >&2
  exit 1
fi

build_pool() {
  local name="$1" count="$2" pool_seed="$3" output="$4"
  echo "[$(date -Is)] building source=$name families=$count seed=$pool_seed output=$output"
  "$PYTHON_BIN" -m dataset.build_hf_arc_mixture \
    --output-dir "$output" \
    --source-count "$name=$count" \
    --seed "$pool_seed"
  cp "$output/mixture_manifest.json" "$LOG_DIR/${name}_manifest.json"
}

build_pool nvarc_v2 3989387 "$SEED" "$NVARC_DIR"
build_pool arc_mega "$MEGA_FAMILIES" "$((SEED + 997))" "$MEGA_DIR"
build_pool arc_gen_v2 125818 "$((SEED + 1994))" "$ARCGEN_DIR"

"$PYTHON_BIN" - "$NVARC_DIR" "$MEGA_DIR" "$ARCGEN_DIR" <<'PY'
import json
from pathlib import Path
import sys

total_families = 0
total_examples = 0
for raw in sys.argv[1:]:
    manifest = json.loads((Path(raw) / "mixture_manifest.json").read_text())
    total_families += int(manifest["total_families"])
    total_examples += int(manifest["total_examples"])
    print(
        f"[pool] {Path(raw).name}: families={manifest['total_families']:,} "
        f"examples={manifest['total_examples']:,}"
    )
print(f"[pool] total unique families={total_families:,} examples={total_examples:,}")
PY

touch "$LOG_DIR/COMPLETE"
echo "[$(date -Is)] all long-run source pools complete"
