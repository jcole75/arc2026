#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp4-32k-c8-strict15-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-32k-c8-holdout15-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_tp4_holdout15_notebook.py
expected_generator_sha=bf20913ba17af15a3cc894bd67421da29c6d68af2607cc9d2907700f250d149f
expected_source_sha=3a492d10c6cf4693d98a3efb0de57a01f5ccf7e075c7f13c342cafa8dc7366d0
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-32k-c8-strict15-kaggle-20260829

cd "$repo"

verify_frozen_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
  .venv/bin/python "$generator" >/dev/null
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

verify_frozen_source
[[ ! -e "$output_root" ]]

quota_json=$(
  PYTHONPATH=scripts .venv/bin/python - <<'PY'
import json
from push_kaggle_kernel import _fetch_gpu_quota_snapshot
print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))
PY
)
remaining=$(
  QUOTA_JSON="$quota_json" .venv/bin/python - <<'PY'
import json, os
print(float(json.loads(os.environ["QUOTA_JSON"])["remaining_unreserved_gpu_hours"]))
PY
)
echo "[$(date -Is)] Kaggle quota snapshot: $quota_json"
REMAINING_GPU_HOURS="$remaining" .venv/bin/python - <<'PY'
import os
raise SystemExit(0 if float(os.environ["REMAINING_GPU_HOURS"]) >= 20.0 else 1)
PY

verify_frozen_source
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title 'Qwen38 FP8 TP4 32K C8 Strict15 20260829' \
  --dataset-source jcole75/arc2026-qwen38-opencode-runtime \
  --dataset-source jcole75/qwen38-vllm026-cu13-runtime-py312 \
  --dataset-source jcole75/arc2-holdout30-drm-diagnostic \
  --model-source mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1 \
  --no-default-datasets \
  --no-default-models \
  --machine-shape NvidiaL4 \
  --accelerator NvidiaL4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 \
  --docker-image-pinning-type original \
  --offline \
  --timeout 21600 \
  --min-remaining-gpu-hours 20

remote_dir=$(mktemp -d)
trap 'rm -rf "$remote_dir"' EXIT
.venv/bin/kaggle kernels pull "$kernel_id" -p "$remote_dir" --metadata
remote_source=$(find "$remote_dir" -maxdepth 1 -type f -name '*.ipynb' -print -quit)
[[ -n "$remote_source" ]]
.venv/bin/python - "$source_path" "$remote_source" <<'PY'
import json
import sys


def joined_source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


local = json.load(open(sys.argv[1]))
remote = json.load(open(sys.argv[2]))
assert local["nbformat"] == remote["nbformat"]
assert local["nbformat_minor"] == remote["nbformat_minor"]
assert local["metadata"] == remote["metadata"]
assert len(local["cells"]) == len(remote["cells"])
for index, (left, right) in enumerate(zip(local["cells"], remote["cells"], strict=True)):
    for key in ("cell_type", "metadata", "id", "execution_count", "outputs"):
        assert left.get(key) == right.get(key), (index, key)
    assert joined_source(left) == joined_source(right), (index, "source")
PY
.venv/bin/python - "$remote_dir/kernel-metadata.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["is_private"] is True, p
assert p["enable_internet"] is False, p
assert p["machine_shape"] == "NvidiaL4", p
assert p["kernel_sources"] == [], p
PY
echo "[$(date -Is)] exact notebook/private/offline/L4 contract verified"

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 30
done

mkdir "$output_root"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force
find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)

[[ -s "$output_root/submission.json" ]]
[[ -s "$output_root/opencode_fallback_records.json" ]]
echo "[$(date -Is)] immutable FP8 TP4 strict15 output archived at $output_root"
