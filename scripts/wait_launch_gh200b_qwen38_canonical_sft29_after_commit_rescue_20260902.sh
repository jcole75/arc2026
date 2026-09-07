#!/usr/bin/env bash
set -Eeuo pipefail

queue_bundle=/home/ubuntu/arc2026-staged/qwen38-canonical-sft29-queue-20260902
sft_bundle=/home/ubuntu/arc2026-staged/qwen38-canonical-sft29-20260902
launcher=$sft_bundle/scripts/launch_gh200b_qwen38_canonical_sft29_sweep_20260902.sh
dependency=/home/ubuntu/arc2026/eval_out/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902
dependency_service=arc-gh200b-qwen38-opencode-commit-rescue-gate8-20260902.service
service_name=arc-gh200b-qwen38-canonical-sft29-sweep-20260902.service
expected_launcher_sha=4a88c89d98ffc47d619403bbfb9619436c2191e84ffd8fa8791b2c0eb094676e
expected_sft_stage_manifest_sha=2d3a3095a4abeaef9ef243ca88119e309f6d8d31c30fa93eee21ad12b6dae3fe

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
fail() {
  printf 'utc=%s\nreason=%s\n' "$(date -u +%FT%TZ)" "$1" >"$queue_bundle/QUEUE_FAILED"
  exit "$2"
}

[[ "$(id -un)" == ubuntu ]]
[[ -x "$launcher" && -s "$sft_bundle/STAGE_SHA256SUMS" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]
[[ "$(sha256sum "$sft_bundle/STAGE_SHA256SUMS" | awk '{print $1}')" == "$expected_sft_stage_manifest_sha" ]]
(cd "$queue_bundle" && sha256sum -c --quiet QUEUE_SHA256SUMS)
(cd "$sft_bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
printf 'utc=%s\nstate=waiting_for_commit_rescue_audit\n' "$(date -u +%FT%TZ)" >"$queue_bundle/QUEUE_STATE"

while true; do
  if [[ -s "$dependency/FAILED" ]] && ! systemctl is-active --quiet "$dependency_service"; then
    fail dependency_failed 20
  fi
  if [[ -s "$dependency/REMOTE_COMPLETE" && -s "$dependency/SERVER_RESTORED" && -s "$dependency/LOCAL_AUDIT_COMPLETE" ]] &&
    ! systemctl is-active --quiet "$dependency_service"; then
    break
  fi
  sleep 30
done

mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3=="active" || $3=="activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]] ||
  fail ownership_conflict 21

printf 'utc=%s\nstate=dependency_audited_launching_sft\n' "$(date -u +%FT%TZ)" >"$queue_bundle/QUEUE_STATE"
say 'commit-rescue audit complete; launching checksum-bound canonical SFT sweep'
exec /usr/bin/timeout --signal=TERM --kill-after=360s 19000s "$launcher"
