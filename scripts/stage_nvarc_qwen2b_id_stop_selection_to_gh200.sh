#!/usr/bin/env bash
set -euo pipefail

LOCAL_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/id_stop_frontier5_s64_v4_r16
REMOTE=ubuntu@192.222.56.189
REMOTE_ROOT=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/receipts/local_id_stop
PYTHON=/home/jcole75/arc2026/.venv/bin/python3

while [[ ! -f "${LOCAL_ROOT}/VERIFY_COMPLETE" ]]; do
  sleep 30
done
for name in analysis.json analysis.md selection.json verification.json FRONTIER_COMPLETE ID_STOP_COMPLETE; do
  if [[ ! -f "${LOCAL_ROOT}/${name}" ]]; then
    echo "Missing local ID-stop artifact: ${name}" >&2
    exit 2
  fi
done

"${PYTHON}" - "${LOCAL_ROOT}" <<'PY'
import hashlib, json
from pathlib import Path
import sys

root=Path(sys.argv[1])
names=("analysis.json","analysis.md","selection.json","verification.json")
receipt={}
for name in names:
    path=root/name
    receipt[name]={"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
path=root/"STAGING_MANIFEST.json"
tmp=path.with_name(path.name+".tmp")
tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
tmp.replace(path)
PY

ssh -o BatchMode=yes "${REMOTE}" "mkdir -p '${REMOTE_ROOT}'"
rsync -a \
  "${LOCAL_ROOT}/analysis.json" \
  "${LOCAL_ROOT}/analysis.md" \
  "${LOCAL_ROOT}/selection.json" \
  "${LOCAL_ROOT}/verification.json" \
  "${LOCAL_ROOT}/STAGING_MANIFEST.json" \
  "${REMOTE}:${REMOTE_ROOT}/"
ssh -o BatchMode=yes "${REMOTE}" "python3 - '${REMOTE_ROOT}'" <<'PY'
import hashlib,json
from pathlib import Path
import sys
root=Path(sys.argv[1])
manifest=json.loads((root/'STAGING_MANIFEST.json').read_text())
for name,record in manifest.items():
    path=root/name
    if path.stat().st_size != record['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise SystemExit(f'hash mismatch: {path}')
(root/'LOCAL_ID_STOP_STAGED').touch()
PY
touch "${LOCAL_ROOT}/GH200_STAGING_COMPLETE"
echo "ID-stop selection staged and verified at $(date --iso-8601=seconds)"
