#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp2x2-l4-runtime-probe-20260829
source_path=scripts/kaggle_runtime_probe_qwen38_fp8_gpu.py
expected_source_sha=1382291c4eb58fed61a0896e022260a57ba1e2ae5b68705f9456b14e2e7d860e
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-tp4-kaggle-probe-20260829-v2

cd "$repo"

verify_frozen_source() {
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
raise SystemExit(0 if float(os.environ["REMAINING_GPU_HOURS"]) >= 45.0 else 1)
PY

verify_frozen_source
echo "[$(date -Is)] pushing corrected private FP8 topology probe"
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title 'Qwen38 FP8 TP2x2 L4 Runtime Probe 20260829' \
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
  --timeout 7200 \
  --min-remaining-gpu-hours 45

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

probe_json="$output_root/fp8_gpu_probe.json"
[[ -s "$probe_json" ]]
.venv/bin/python - "$probe_json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
summary = {
    "success": p.get("success"),
    "error": p.get("error"),
    "cuda_link_bridge": p.get("cuda_link_bridge"),
    "baseline_success": (p.get("baseline") or {}).get("success"),
    "baseline_rate": ((p.get("baseline") or {}).get("workload") or {}).get(
        "aggregate_completion_tokens_per_second"
    ),
    "mtp_k1_success": (p.get("mtp_k1") or {}).get("success"),
    "mtp_k1_speed_ratio": p.get("mtp_k1_synthetic_speed_ratio"),
    "tp4_32k_c8_success": (p.get("tp4_32k_c8") or {}).get("success"),
    "tp4_32k_c8_rate": ((p.get("tp4_32k_c8") or {}).get("workload") or {}).get(
        "aggregate_completion_tokens_per_second"
    ),
    "tp4_vs_tp2x2_speed_ratio": p.get(
        "tp4_32k_c8_vs_tp2x2_16k_c16_synthetic_speed_ratio"
    ),
    "tp4_mtp_k1_success": (p.get("tp4_32k_c8_mtp_k1") or {}).get("success"),
    "tp4_mtp_k1_speed_ratio": p.get("tp4_32k_mtp_k1_synthetic_speed_ratio"),
}
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] immutable corrected probe output archived at $output_root"
