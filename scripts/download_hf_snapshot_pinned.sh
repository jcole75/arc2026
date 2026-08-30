#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 REPO_ID REVISION TARGET_DIR" >&2
  exit 2
fi

repo_id=$1
revision=$2
target_dir=$3
venv_dir=/home/ubuntu/.venvs/hf-snapshot-download-20260828

case "$target_dir" in
  /lambda/nfs/east-3/arc2026-drm/models/*) ;;
  *)
    echo "refusing non-model target: $target_dir" >&2
    exit 2
    ;;
esac

mkdir -p "$(dirname "$target_dir")"
if [[ -f "$target_dir/SNAPSHOT_COMPLETE.json" ]]; then
  python3 - "$target_dir/SNAPSHOT_COMPLETE.json" "$repo_id" "$revision" <<'PY'
import json, sys
path, repo_id, revision = sys.argv[1:]
data = json.load(open(path))
if data.get("repo_id") != repo_id or data.get("revision") != revision:
    raise SystemExit("existing completion marker does not match requested snapshot")
print(f"already complete: {repo_id}@{revision}")
PY
  exit 0
fi

if [[ ! -x "$venv_dir/bin/python" ]]; then
  python3 -m venv "$venv_dir"
  "$venv_dir/bin/python" -m pip install --disable-pip-version-check \
    'huggingface_hub[hf_xet]==0.35.3'
fi

HF_HUB_ENABLE_HF_TRANSFER=0 "$venv_dir/bin/python" - \
  "$repo_id" "$revision" "$target_dir" <<'PY'
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

repo_id, revision, target_value = sys.argv[1:]
target = Path(target_value)
resolved = snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=target,
    max_workers=4,
)
files = []
for path in sorted(target.rglob("*")):
    if path.is_file() and ".cache/huggingface" not in path.as_posix():
        files.append({"path": str(path.relative_to(target)), "bytes": path.stat().st_size})
marker = {
    "format_version": 1,
    "repo_id": repo_id,
    "revision": revision,
    "resolved_path": str(resolved),
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "file_count": len(files),
    "total_bytes": sum(row["bytes"] for row in files),
    "files": files,
}
tmp = target / "SNAPSHOT_COMPLETE.json.tmp"
tmp.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
tmp.replace(target / "SNAPSHOT_COMPLETE.json")
print(json.dumps({key: marker[key] for key in (
    "repo_id", "revision", "file_count", "total_bytes", "completed_utc"
)}, sort_keys=True))
PY
