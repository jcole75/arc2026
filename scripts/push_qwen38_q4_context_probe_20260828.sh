#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-q4-context-c4-l4-runtime-probe-20260829
source_path=scripts/kaggle_runtime_probe_qwen38_q4_contexts_gpu.py
expected_source_sha=408ec4f145009c491967ac3ffce0088cc2c04079b48a5396085541ab62b9ae9f
output_root=/media/jcole75/8T/arc2026-runs/qwen38-q4-context-c4-kaggle-probe-20260829-v2

cd "$repo"

verify_frozen_source() {
  [[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
}

verify_frozen_source
[[ ! -e "$output_root" ]]

echo "[$(date -Is)] pushing exact private Q4 four-slot context probe"
.venv/bin/python scripts/push_kaggle_kernel.py \
  --source "$source_path" \
  --output-dir dist/kaggle-kernels \
  --kernel-id "$kernel_id" \
  --title 'Qwen38 Q4 Context C4 L4 Runtime Probe 20260829' \
  --competition-source arc-prize-2026-arc-agi-2 \
  --dataset-source jcole75/arc2026-qwen38-opencode-runtime \
  --dataset-source selahattinkabasakal/qwen3-8-gguf \
  --dataset-source jcole75/arc2-holdout30-drm-diagnostic \
  --no-default-datasets \
  --no-default-models \
  --machine-shape NvidiaL4 \
  --accelerator NvidiaL4 \
  --docker-image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 \
  --docker-image-pinning-type original \
  --offline \
  --timeout 3600 \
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

probe_json="$output_root/q4_context_probe.json"
[[ -s "$probe_json" ]]
.venv/bin/python - "$probe_json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print(json.dumps({
    "success": p.get("success"),
    "error": p.get("error"),
    "recommended": p.get("recommended"),
    "configs": [
        {
            "label": row.get("label"),
            "success": row.get("success"),
            "error": row.get("error"),
            "slot_context": row.get("expected_slot_context"),
            "startup_seconds": row.get("startup_seconds"),
            "aggregate_completion_tokens_per_second": (
                row.get("workload") or {}
            ).get("aggregate_completion_tokens_per_second"),
        }
        for row in p.get("configs", [])
    ],
}, indent=2, sort_keys=True))
PY

echo "[$(date -Is)] immutable Q4 context probe output archived at $output_root"
