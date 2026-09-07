#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.56.189
unit=arc-gh200b-qwen38-vllm028-rswa4096-c4-smoke-20260831.service
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_vllm028_rswa_window4096_c4_smoke_gh200b_20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_vllm028_rswa_window4096_c4_smoke_gh200b_20260831
plan=/home/jcole75/arc2026/docs/experiments/qwen38_vllm028_rswa_window4096_c4_smoke_gh200b_plan_20260831.json
guard=/home/jcole75/arc2026/scripts/run_gh200b_vllm028_qwen38_rswa_benchmark_20260831.sh
recovery_receipt=/home/jcole75/arc2026/eval_out/qwen38_vllm028_rswa_window4096_c4_smoke_gh200b_20260831_recovery_receipt.json

[[ ! -e $archive ]]
[[ $(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active '$unit' || true") != active ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -f '$remote_root/BENCHMARK_COMPLETE'; sudo docker inspect -f '{{.State.Running}}' qwen38-nvfp4-opencode-taskgroup-c30 | grep -qx true; curl -fsS --max-time 20 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; ids=[x.get(\"id\") for x in json.load(sys.stdin).get(\"data\",[])]; raise SystemExit(0 if ids == [\"qwen38-nvfp4\"] else 1)'"

mkdir -p "$archive"
rsync -a --protect-args "$host:$remote_root/" "$archive/"
cp "$plan" "$guard" "$recovery_receipt" "$archive/"

jq -e '.status == "PASS"' "$archive/full/benchmark/summary.json" >/dev/null
jq -e '.status == "PASS"' "$archive/rswa4096/benchmark/summary.json" >/dev/null
jq -e '.status == "PASS"' "$archive/COMPARISON.json" >/dev/null
jq -e '.status == "PASS" and .production_container.running == true and .production_api.served_model == "qwen38-nvfp4"' "$archive/$(basename "$recovery_receipt")" >/dev/null

# shellcheck disable=SC2094 # SHA256SUMS is excluded before the redirected file exists.
(
  cd "$archive"
  find . -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE.json -print0 \
    | sort -z \
    | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)

sums_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
comparison_sha=$(sha256sum "$archive/COMPARISON.json" | awk '{print $1}')
jq -n \
  --arg completed_at "$(date -u +%FT%TZ)" \
  --arg sums_sha "$sums_sha" \
  --arg comparison_sha "$comparison_sha" \
  '{
    schema_version: "qwen38-vllm028-rswa-paired-smoke-audit-v1",
    status: "PASS",
    completed_at: $completed_at,
    sha256sums_sha256: $sums_sha,
    comparison_sha256: $comparison_sha,
    production_restored: true,
    production_restore_evidence: "independent post-timeout recovery receipt"
  }' >"$archive/AUDIT_COMPLETE.json"
chmod -R a-w "$archive"
printf 'archive=%s\nsha256sums_sha256=%s\n' "$archive" "$sums_sha"
