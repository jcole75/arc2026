#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
upstream_kernel=jcole75/qwen38-fp8-tp2x2-32k-c4-matched-probe-20260829
kernel_id=jcole75/qwen38-fp8-tp4-65k-c4-easy4-gate-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-65k-c4-easy4-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_tp4_holdout15_notebook.py
expected_generator_sha=747317035c6c8f558c12e3a2901226d783dba150745472c60d32d90374ee6f0c
expected_source_sha=7aabe809a1f92ecb00ba5fe7bbd37f67e262728b425d0a67b2a719faf467fcb7
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-easy4-kaggle-20260829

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
if .venv/bin/kaggle kernels status "$kernel_id" >/dev/null 2>&1; then
  echo "[$(date -Is)] refusing to create another version of existing $kernel_id" >&2
  exit 1
fi

while true; do
  status=$(.venv/bin/kaggle kernels status "$upstream_kernel")
  echo "[$(date -Is)] matched probe: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
done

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
raise SystemExit(0 if float(os.environ["REMAINING_GPU_HOURS"]) >= 5.0 else 1)
PY

verify_frozen_source
echo "[$(date -Is)] pushing private four-task TP4/c4 positive-control gate"
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title 'Qwen38 FP8 TP4 65K C4 Easy4 Gate 20260829' \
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
  --timeout 4500 \
  --min-remaining-gpu-hours 5

remote_dir=$(mktemp -d)
trap 'rm -rf "$remote_dir"' EXIT
.venv/bin/kaggle kernels pull "$kernel_id" -p "$remote_dir" --metadata
remote_source=$(find "$remote_dir" -maxdepth 1 -type f -name '*.ipynb' -print -quit)
[[ -n "$remote_source" ]]
.venv/bin/python - "$source_path" "$remote_source" <<'PY'
import json, sys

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
echo "[$(date -Is)] exact easy4 notebook/private/offline/L4 contract verified"

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] easy4 gate: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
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
echo "[$(date -Is)] immutable four-task FP8 TP4 gate archived at $output_root"
