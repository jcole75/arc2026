#!/usr/bin/env bash
set -Eeuo pipefail

# Dependency waiter. It performs read-only checks while the current A
# untouched13 service is active, then hands off to the immutable launcher only
# after the service, its inline finalizer, and the selected adapter are ready.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-step5-independent8-20260830
eval_out=$repo/eval_out
predecessor=arc-gh200a-qwen38-arc2-skill-v2-untouched13-ab-20260829.service
pre_complete=$eval_out/qwen38_arc2_skill_v2_untouched13_ab.COMPLETE
pre_audit=$eval_out/qwen38_arc2_skill_v2_untouched13_ab_archive_gh200a_20260829/AUDIT_COMPLETE
launcher=$bundle/scripts/launch_gh200a_qwen38_opsd_step5_independent8_bf16_c8_20260830.sh
adapter=$eval_out/qwen38_opsd_selected_adapter_seed20260830_20260830/step_5
adapter_ready=$adapter/ADAPTER_STAGED
state=$eval_out/qwen38_opsd_step5_independent8_ab.queue_state
failed=$eval_out/qwen38_opsd_step5_independent8_ab.QUEUE_FAILED
lock_file=$eval_out/.gh200a-opsd-step5-independent8.queue.lock
production_container=qwen38-opencode-precommit-fixed-c30
expected_adapter_sha=faac1d17509a13df218773d5beb792397c09b48d35f011c5f14c6df7911d3f3e
expected_adapter_config_sha=4bccf0f95637ce15e6cf3089907251ff4d39765ec019dee9c13ad6c3ac49b30f

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
mark_failed() {
  local rc=$1 reason=$2
  printf 'status=failed\nreason=%s\nfailed_at=%s\nrc=%s\n' "$reason" "$(date -Is)" "$rc" >"$state"
  printf '%s\n' "$(date -Is)" >"$failed"
  exit "$rc"
}
write_state() {
  printf 'status=%s\nphase=%s\npredecessor=%s\npredecessor_complete_marker=%s\npredecessor_archive_audit_marker=%s\nadapter_ready_marker=%s\nupdated_at=%s\n' \
    "$1" "$2" "$predecessor" "$pre_complete" "$pre_audit" "$adapter_ready" "$(date -Is)" >"$state"
}

cd "$repo"
mkdir -p "$eval_out"
exec 9>"$lock_file"
flock -n 9 || mark_failed 11 duplicate_queue_waiter
[[ -x "$launcher" ]] || mark_failed 12 missing_launcher
[[ -s "$bundle/SHA256SUMS" ]] || mark_failed 12 missing_bundle_manifest
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS) || mark_failed 12 bundle_hash_mismatch
[[ ! -e "$failed" ]] || mark_failed 13 prior_queue_failure_marker
[[ ! -e "$eval_out/qwen38_opsd_step5_independent8_ab.COMPLETE" ]] || mark_failed 12 successor_already_complete
[[ ! -e "$eval_out/qwen38_opsd_step5_independent8_ab.FAILED" ]] || mark_failed 12 successor_already_failed
[[ ! -e "$eval_out/qwen38_opsd_step5_independent8_control_bf16_c8_gh200a_20260830" ]] || mark_failed 12 successor_root_exists
[[ ! -e "$eval_out/qwen38_opsd_step5_independent8_lora_step5_bf16_c8_gh200a_20260830" ]] || mark_failed 12 successor_root_exists

write_state queued_waiting_for_predecessor systemd_after_and_marker_gate
say "waiting for predecessor service and its explicit completion/audit markers: $predecessor"
while systemctl --user is-active --quiet "$predecessor"; do
  sleep 20
done
if ! [[ -e "$pre_complete" && -e "$pre_audit" ]]; then
  if systemctl --user is-failed --quiet "$predecessor"; then
    mark_failed 13 predecessor_failed_without_audit
  fi
  write_state waiting_for_predecessor_finalizer inactive_without_markers
  until [[ -e "$pre_complete" && -e "$pre_audit" ]]; do
    if systemctl --user is-failed --quiet "$predecessor"; then
      mark_failed 13 predecessor_failed_without_audit
    fi
    sleep 20
  done
fi
write_state predecessor_complete waiting_for_adapter
say "predecessor and inline finalizer/audit are complete; waiting for staged selected adapter"
until [[ -s "$adapter_ready" ]]; do
  sleep 20
done
grep -qx "adapter_sha256=$expected_adapter_sha" "$adapter_ready" || mark_failed 14 adapter_marker_hash_mismatch
grep -qx "adapter_config_sha256=$expected_adapter_config_sha" "$adapter_ready" || mark_failed 14 adapter_marker_hash_mismatch
[[ -s "$adapter/adapter_model.safetensors" ]] || mark_failed 14 adapter_missing
[[ -s "$adapter/adapter_config.json" ]] || mark_failed 14 adapter_config_missing
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == "$expected_adapter_sha" ]] || mark_failed 14 adapter_hash_mismatch
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == "$expected_adapter_config_sha" ]] || mark_failed 14 adapter_config_hash_mismatch

write_state adapter_verified waiting_for_evaluator_drain
for _ in $(seq 1 90); do
  hit=$(pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[e]val_qwen38_opsd_merged_adapter_dev8\.py' || true)
  [[ -z "$hit" ]] && break
  sleep 10
done
hit=$(pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[e]val_qwen38_opsd_merged_adapter_dev8\.py' || true)
[[ -z "$hit" ]] || mark_failed 15 "evaluator_still_active:$hit"
[[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}' 2>/dev/null || true)" == true ]] || mark_failed 15 production_container_not_running
curl -fsS --max-time 15 http://127.0.0.1:8000/health >/dev/null || mark_failed 15 production_vllm_unhealthy
curl -fsS --max-time 15 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)' || mark_failed 15 production_model_not_served
write_state handoff_ready launching_after_all_gates
printf 'predecessor=%s\npredecessor_complete=%s\npredecessor_archive_audit=%s\nadapter_sha256=%s\nadapter_config_sha256=%s\nqueued_at=%s\n' \
  "$predecessor" "$pre_complete" "$pre_audit" "$expected_adapter_sha" "$expected_adapter_config_sha" "$(date -Is)" >"$eval_out/qwen38_opsd_step5_independent8_ab.HANDOFF_READY"
say "all dependency gates passed; launching successor under 14,400-second bound"
exec timeout --foreground 14400 /bin/bash "$launcher"
