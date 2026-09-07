#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.56.189
unit=arc-gh200b-qwen38-prefix-sliding-rswa2048-long-c10-20260831.service
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_20260831
plan=/home/jcole75/arc2026/docs/experiments/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_plan_20260831.json
launcher=/home/jcole75/arc2026/scripts/run_gh200b_vllm028_qwen38_rswa2048_long_c10_20260831.sh
runner=/home/jcole75/arc2026/scripts/run_vllm_rswa_concurrency_frontier.py
collector=/home/jcole75/arc2026/scripts/collect_gh200b_vllm028_qwen38_rswa2048_long_c10_20260831.sh

[[ ! -e $archive ]]
[[ $(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active '$unit' || true") != active ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -f '$remote_root/BENCHMARK_COMPLETE' -a -f '$remote_root/PRODUCTION_RESTORED'; sudo docker inspect -f '{{.Id}} {{.State.Running}} {{.Image}}' qwen38-nvfp4-opencode-taskgroup-c30 | grep -qx 'f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943 true sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d'; curl -fsS --max-time 20 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; rows=json.load(sys.stdin).get(\"data\",[]); raise SystemExit(0 if len(rows)==1 and rows[0].get(\"id\")==\"qwen38-nvfp4\" else 1)'; curl -fsS --max-time 20 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_running\\{.*\\} 0(\\.0)?$'; curl -fsS --max-time 20 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_waiting\\{.*\\} 0(\\.0)?$'"

mkdir -p "$archive"
rsync -a --protect-args "$host:$remote_root/" "$archive/"
cp "$plan" "$launcher" "$runner" "$collector" "$archive/"

python3 - "$archive" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
errors = []
expected = {
    "full": "qwen38-vllm028-full-long-c10",
    "rswa2048": "qwen38-vllm028-rswa2048-long-c10",
}
rows = {}
for arm, model in expected.items():
    path = root / arm / "c10" / "summary.json"
    if not path.exists():
        errors.append(f"missing {path.relative_to(root)}")
        continue
    row = json.loads(path.read_text())
    rows[arm] = row
    if row.get("status") != "PASS" or row.get("request_errors") != 0:
        errors.append(f"{arm} not clean PASS")
    if row.get("model") != model or row.get("concurrency") != 10:
        errors.append(f"{arm} model/concurrency mismatch")
    if row.get("prompt_sha256") != "c64e2cf5713ef86905a0929b2a880a090c48a71566432c5c82b02ea7c4306521":
        errors.append(f"{arm} prompt mismatch")
    if row.get("prompt_tokens_per_request") != 4890:
        errors.append(f"{arm} prompt token mismatch")
    if row.get("max_model_len") != 32768 or row.get("max_tokens") != 16384:
        errors.append(f"{arm} horizon mismatch")
    if row.get("test_labels_accessed") is not False:
        errors.append(f"{arm} label-safety mismatch")

if set(rows) == set(expected):
    full = rows["full"]
    rswa = rows["rswa2048"]
    ratios = {
        "completion_tokens_per_second": rswa["completion_tokens_per_second"] / full["completion_tokens_per_second"],
        "wall_seconds": rswa["wall_seconds"] / full["wall_seconds"],
        "kv_usage": rswa["max_sampled_kv_cache_usage_perc"] / full["max_sampled_kv_cache_usage_perc"],
    }
    capacity = rswa["max_sampled_running"] >= 10 and float(rswa.get("preemptions_delta") or 0) == 0
    resource = ratios["kv_usage"] <= 0.90
    advantage = float(full.get("preemptions_delta") or 0) > 0 or ratios["completion_tokens_per_second"] >= 1.05
else:
    ratios = {}
    capacity = resource = advantage = False

audit = {
    "schema_version": "qwen38-vllm028-prefix-sliding-rswa2048-long-c10-independent-audit-v1",
    "status": "PASS" if not errors else "FAIL",
    "errors": errors,
    "ratios": ratios,
    "decision": "ARC_QUALITY_GATE_JUSTIFIED" if not errors and capacity and resource and advantage else "NO_PROMOTION",
    "quality_claim": False,
    "test_labels_accessed": False,
    "production_restored": True,
}
(root / "INDEPENDENT_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(json.dumps(audit, indent=2, sort_keys=True))
if errors:
    raise SystemExit(1)
PY

if rg -n -i 'out of memory|cuda error|engine core failed|traceback \(most recent call last\)' \
  "$archive"/full/server.final.log "$archive"/rswa2048/server.final.log \
  >"$archive/server_error_scan.txt"; then
  printf 'unexpected server failure signature found\n' >&2
  exit 1
fi
printf 'no fatal server signatures\n' >"$archive/server_error_scan.txt"

# shellcheck disable=SC2094 # SHA256SUMS is excluded before redirected output exists.
(
  cd "$archive"
  find . -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE.json -print0 \
    | sort -z \
    | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
sums_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
audit_sha=$(sha256sum "$archive/INDEPENDENT_AUDIT.json" | awk '{print $1}')
jq -n \
  --arg completed_at "$(date -u +%FT%TZ)" \
  --arg sums_sha "$sums_sha" \
  --arg audit_sha "$audit_sha" \
  '{
    schema_version: "qwen38-vllm028-prefix-sliding-rswa2048-long-c10-audit-complete-v1",
    status: "PASS",
    completed_at: $completed_at,
    sha256sums_sha256: $sums_sha,
    independent_audit_sha256: $audit_sha,
    production_restored: true
  }' >"$archive/AUDIT_COMPLETE.json"
chmod -R a-w "$archive"
printf 'archive=%s\nsha256sums_sha256=%s\n' "$archive" "$sums_sha"
