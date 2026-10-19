#!/usr/bin/env bash
set -Eeuo pipefail

# Fetch the pinned, llama.cpp-compatible dots3-note IQ2_XS quant to the GH200's
# local NVMe.  This stage deliberately does not acquire or touch the GPU.

readonly repo='bartowski/dots-studio_dots3-note-prev-GGUF'
readonly revision='b5e996be8568b43a95c1b2ab9ae1ec0eab6cf6a0'
readonly include='dots-studio_dots3-note-prev-IQ2_XS/*'
readonly root='/home/ubuntu/models/dots3-note-prev-iq2xs-b5e996be'
readonly run='/home/ubuntu/arc2026-staged/dots3-note-iq2xs-fetch-20260921'
readonly hf='/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/venv-lego/bin/hf'

mkdir -p "$root" "$run"

python3 - "$run/PLAN.json" <<'PY'
import json, pathlib
path = pathlib.Path(__import__('sys').argv[1])
path.write_text(json.dumps({
    'schema': 'dots3-note-iq2xs-fetch-v1',
    'repository': 'bartowski/dots-studio_dots3-note-prev-GGUF',
    'revision': 'b5e996be8568b43a95c1b2ab9ae1ec0eab6cf6a0',
    'include': 'dots-studio_dots3-note-prev-IQ2_XS/*',
    'destination': '/home/ubuntu/models/dots3-note-prev-iq2xs-b5e996be',
    'storage': 'GH200 local root volume; no NFS model transfer',
    'gpu_used': False,
}, indent=2, sort_keys=True) + '\n')
PY

started=$(date +%s)
printf '{"status":"running","started_unix":%s}\n' "$started" >"$run/STATUS.json"

set +e
"$hf" download "$repo" --revision "$revision" --include "$include" \
  --local-dir "$root" >"$run/hf-download.log" 2>&1
rc=$?
set -e

finished=$(date +%s)
if [[ "$rc" -ne 0 ]]; then
  python3 - "$run/STATUS.json" "$started" "$finished" "$rc" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    'status': 'failed', 'started_unix': int(sys.argv[2]),
    'finished_unix': int(sys.argv[3]), 'returncode': int(sys.argv[4]),
}, indent=2, sort_keys=True) + '\n')
PY
  exit "$rc"
fi

mapfile -t shards < <(find "$root/dots-studio_dots3-note-prev-IQ2_XS" \
  -maxdepth 1 -type f -name '*.gguf' -print | sort)
[[ "${#shards[@]}" -eq 3 ]] || { echo "expected 3 GGUF shards, found ${#shards[@]}" >&2; exit 74; }

sha256sum "${shards[@]}" >"$run/SHA256SUMS"
python3 - "$run/FETCH_COMPLETE.json" "$started" "$finished" "$revision" "${shards[@]}" <<'PY'
import json, pathlib, sys
target = pathlib.Path(sys.argv[1])
started, finished, revision = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
files = []
for raw in sys.argv[5:]:
    p = pathlib.Path(raw)
    files.append({'path': str(p), 'bytes': p.stat().st_size})
target.write_text(json.dumps({
    'status': 'complete', 'revision': revision,
    'started_unix': started, 'finished_unix': finished,
    'elapsed_seconds': finished - started,
    'file_count': len(files), 'total_bytes': sum(x['bytes'] for x in files),
    'files': files,
}, indent=2, sort_keys=True) + '\n')
(target.parent / 'STATUS.json').write_text(json.dumps({
    'status': 'complete', 'finished_unix': finished,
}, indent=2, sort_keys=True) + '\n')
PY
