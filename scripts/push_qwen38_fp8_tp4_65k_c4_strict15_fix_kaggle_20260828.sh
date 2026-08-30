#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp4-32k-c8-strict15-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-32k-c8-holdout15-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_tp4_holdout15_notebook.py
expected_generator_sha=e67eb83e4e05f031ab7cc6586f68a1a14752b192c1ec81f4751617d723fbd71a
expected_source_sha=de6a3cb25b1cc1eb45239e245803ece714e3be99bc0f11227c253b2fba666233
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-strict15-fix-v2-kaggle-20260829
state_root=/media/jcole75/8T/arc2026-runs/.kaggle-qwen38-fp8-tp4-65k-c4-fix-v2-state
push_marker="$state_root/pushed-source.sha256"
old_monitor=arc-kaggle-qwen38-fp8-tp4-strict15-monitor-20260828.service

cd "$repo"

verify_frozen_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
  .venv/bin/python "$generator" >/dev/null
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

verify_frozen_source
[[ -s "$solutions" ]]
[[ ! -e "$output_root" ]]

# The v1 output request is version-bound once the Kaggle client has resolved
# its file URLs. It can finish sealing in parallel; do not let a stalled copy
# of disposable runtime binaries hold GPU experiments idle.
if systemctl --user is-active --quiet "$old_monitor"; then
  echo "[$(date -Is)] invalid v1 archive remains active on version-bound URLs"
fi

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

mkdir -p "$state_root"
if [[ ! -s "$push_marker" ]] || [[ "$(tr -d '\n' <"$push_marker")" != "$expected_source_sha" ]]; then
  verify_frozen_source
  .venv/bin/python scripts/push_kaggle_kernel.py \
    --source "$source_path" \
    --output-dir dist/kaggle-kernels \
    --kernel-id "$kernel_id" \
    --title 'Qwen38 FP8 TP4 65K C4 Strict15 Fix 20260829' \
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
  printf '%s\n' "$expected_source_sha" >"$push_marker"
fi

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
assert local["metadata"] == remote["metadata"]
assert len(local["cells"]) == len(remote["cells"])
for index, (left, right) in enumerate(zip(local["cells"], remote["cells"], strict=True)):
    assert left.get("cell_type") == right.get("cell_type"), index
    assert left.get("metadata") == right.get("metadata"), index
    assert joined_source(left) == joined_source(right), index
PY
.venv/bin/python - "$remote_dir/kernel-metadata.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["is_private"] is True, p
assert p["enable_internet"] is False, p
assert p["machine_shape"] == "NvidiaL4", p
assert p["kernel_sources"] == [], p
PY
echo "[$(date -Is)] exact corrected notebook/private/offline/L4 contract verified"

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 60
done

mkdir "$output_root"
printf '%s\n' "$status" >"$output_root/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force

if [[ -s "$output_root/opencode_fallback_records.json" ]]; then
  rescore_args=(
    --records "$output_root/opencode_fallback_records.json"
    --solutions "$solutions"
    --output "$output_root/independent_score.json"
  )
  if [[ -s "$output_root/opencode_orchestrator_state.json" ]]; then
    rescore_args+=(--orchestrator-state "$output_root/opencode_orchestrator_state.json")
  fi
  .venv/bin/python scripts/independent_rescore_opencode_records.py "${rescore_args[@]}"
fi

find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] immutable corrected FP8 TP4 gate archived at $output_root"
