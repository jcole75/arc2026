#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
upstream_kernel=jcole75/qwen38-fp8-tp4-65k-c4-strict15-fix-20260829
kernel_id=jcole75/qwen38-fp8-tp2x2-32k-c4-matched-probe-20260829
source_path=scripts/kaggle_runtime_probe_qwen38_fp8_gpu.py
expected_source_sha=2e45b853ff15e02650742721df74beddc37728ec07c960d75d60ad082b3239aa
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-32k-c4-matched-kaggle-probe-20260829
prior_probe=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-tp4-kaggle-probe-20260829-v2/fp8_gpu_probe.json

cd "$repo"

verify_frozen_source() {
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

verify_frozen_source
[[ ! -e "$output_root" ]]
[[ -s "$prior_probe" ]]

while true; do
  status=$(.venv/bin/kaggle kernels status "$upstream_kernel")
  echo "[$(date -Is)] upstream: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 60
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
raise SystemExit(0 if float(os.environ["REMAINING_GPU_HOURS"]) >= 2.0 else 1)
PY

verify_frozen_source
echo "[$(date -Is)] pushing private matched TP2x2 32K/c4 probe"
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title 'Qwen38 FP8 TP2x2 32K c4 Matched Probe 20260829' \
  --competition-source arc-prize-2026-arc-agi-2 \
  --dataset-source jcole75/qwen38-vllm026-cu13-runtime-py312 \
  --model-source mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1 \
  --no-default-datasets \
  --no-default-models \
  --machine-shape NvidiaL4 \
  --accelerator NvidiaL4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 \
  --docker-image-pinning-type original \
  --offline \
  --timeout 3600 \
  --min-remaining-gpu-hours 2

remote_dir=$(mktemp -d)
trap 'rm -rf "$remote_dir"' EXIT
.venv/bin/kaggle kernels pull "$kernel_id" -p "$remote_dir" --metadata
remote_source=$(find "$remote_dir" -maxdepth 1 -type f -name '*.py' -print -quit)
[[ -n "$remote_source" ]]
[[ "$(sha256sum "$remote_source" | awk '{print $1}')" == "$expected_source_sha" ]]
.venv/bin/python - "$remote_dir/kernel-metadata.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["is_private"] is True, p
assert p["enable_internet"] is False, p
assert p["machine_shape"] == "NvidiaL4", p
PY
echo "[$(date -Is)] exact remote source/private/offline/L4 contract verified"

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] matched probe: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 30
done

mkdir "$output_root"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force
probe_json="$output_root/fp8_gpu_probe.json"
[[ -s "$probe_json" ]]

.venv/bin/python - "$probe_json" "$prior_probe" "$output_root/comparison.json" <<'PY'
import json, pathlib, sys

current = json.load(open(sys.argv[1]))
prior = json.load(open(sys.argv[2]))
arm = current.get("tp2x2_32k_c4") or {}
workload = arm.get("workload") or {}
tp2_rate = workload.get("aggregate_completion_tokens_per_second")
tp4_rate = ((prior.get("tp4_32k_c8") or {}).get("workload") or {}).get(
    "aggregate_completion_tokens_per_second"
)
assert current.get("success") is True, current.get("error")
assert current.get("probe_mode") == "tp2x2-32k-c4", current.get("probe_mode")
assert arm.get("success") is True, arm.get("error")
assert workload.get("request_count") == 8, workload
assert workload.get("accepted_count") == 8, workload
assert isinstance(tp2_rate, (int, float)) and tp2_rate > 0, tp2_rate
assert isinstance(tp4_rate, (int, float)) and tp4_rate > 0, tp4_rate
comparison = {
    "matched_context": 32768,
    "matched_global_sequences": 8,
    "tp2x2_32k_c4_completion_tokens_per_second": tp2_rate,
    "archived_tp4_32k_c8_completion_tokens_per_second": tp4_rate,
    "tp2x2_over_tp4_speed_ratio": tp2_rate / tp4_rate,
}
pathlib.Path(sys.argv[3]).write_text(
    json.dumps(comparison, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(comparison, indent=2, sort_keys=True))
PY

find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] immutable matched probe output archived at $output_root"
