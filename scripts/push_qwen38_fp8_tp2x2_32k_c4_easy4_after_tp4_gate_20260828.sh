#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
upstream_kernel=jcole75/qwen38-fp8-tp4-65k-c4-easy4-gate-20260829
upstream_archive=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-easy4-kaggle-20260829
kernel_id=jcole75/qwen38-fp8-tp2x2-65k-c4-easy4-nccl-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c4-easy4-fp8kv-kaggle.ipynb
generator=scripts/create_opencode_qwen38_fp8_tp2x2_easy4_notebook.py
expected_generator_sha=6ada3a09f8bea9aec93dc3d8519f13301aa00315b5e9b1f319f9cda4bee69355
expected_source_sha=507cabfc0de7bab9ca3b02405b980a71e6d88210820f46c59ef3c3bd20654ac2
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-65k-c4-easy4-nccl-kaggle-20260829

cd "$repo"

verify_frozen_source() {
  [[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
  PYTHONPATH=scripts .venv/bin/python "$generator" >/dev/null
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

verify_frozen_source
[[ -s "$solutions" ]]
[[ ! -e "$output_root" ]]
kernel_exists=false
if .venv/bin/kaggle kernels status "$kernel_id" >/dev/null 2>&1; then
  kernel_exists=true
  echo "[$(date -Is)] recovering already-pushed version 1 at its Kaggle-canonicalized slug"
fi

while true; do
  status=$(.venv/bin/kaggle kernels status "$upstream_kernel")
  echo "[$(date -Is)] TP4 easy4 predecessor: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
done
[[ "$status" == *COMPLETE* ]]

echo "[$(date -Is)] waiting for immutable TP4 timing-failure archive"
while [[ ! -s "$upstream_archive/opencode_coverage_report.json" ||
         ! -s "$upstream_archive/SHA256SUMS" ]]; do
  sleep 15
done
(cd "$upstream_archive" && sha256sum -c SHA256SUMS >/dev/null)

.venv/bin/python - "$upstream_archive/opencode_coverage_report.json" <<'PY'
import json, sys

coverage = json.load(open(sys.argv[1]))
if coverage.get("planned_tasks") != 4:
    raise SystemExit("TP4 easy4 timing audit has the wrong task count")
if coverage.get("identity_completed_tasks") != 0 or coverage.get("coverage_useful_tasks") != 0:
    raise SystemExit("TP4 easy4 result changed; do not classify it as the preregistered timing failure")
if float(coverage.get("elapsed_seconds_including_server_startup") or 0) < 3600:
    raise SystemExit("TP4 easy4 timing audit ended unexpectedly early")
print("TP4 easy4 confirmed infrastructure-valid but timing-inconclusive; extending TP2x2 gate")
PY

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
if [[ "$kernel_exists" != true ]]; then
  echo "[$(date -Is)] pushing private four-task TP2x2/32K quality gate"
  .venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
    --title 'Qwen38 FP8 TP2x2 65K C4 Easy4 NCCL 20260829' \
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
  --timeout 6300 \
    --min-remaining-gpu-hours 5
fi

remote_dir=$(mktemp -d)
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
assert p["id"] == "jcole75/qwen38-fp8-tp2x2-65k-c4-easy4-nccl-20260829", p
assert p["is_private"] is True, p
assert p["enable_internet"] is False, p
assert p["machine_shape"] == "NvidiaL4", p
assert p["kernel_sources"] == [], p
PY
echo "[$(date -Is)] exact TP2x2 easy4 notebook/private/offline/L4 contract verified"

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] TP2x2 easy4 gate: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
done

mkdir "$output_root"
printf '%s\n' "$status" >"$output_root/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force
record_count=0
if [[ -s "$output_root/opencode_fallback_records.json" ]]; then
  record_count=$(
    .venv/bin/python - "$output_root/opencode_fallback_records.json" <<'PY'
import json, sys

payload = json.load(open(sys.argv[1]))
if isinstance(payload, list):
    print(len(payload))
elif isinstance(payload, dict):
    records = payload.get("records", payload.get("results", []))
    print(len(records) if isinstance(records, list) else 0)
else:
    print(0)
PY
  )
fi
if (( record_count > 0 )); then
  rescore_args=(
    --records "$output_root/opencode_fallback_records.json"
    --solutions "$solutions"
    --output "$output_root/independent_score.json"
  )
  if [[ -s "$output_root/opencode_orchestrator_state.json" ]]; then
    rescore_args+=(--orchestrator-state "$output_root/opencode_orchestrator_state.json")
  fi
  .venv/bin/python scripts/independent_rescore_opencode_records.py "${rescore_args[@]}"
else
  printf '{"classification":"timing_or_execution_failure","record_count":0}\n' \
    >"$output_root/zero_record_audit.json"
fi
find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] immutable TP2x2 easy4 gate archived at $output_root"
