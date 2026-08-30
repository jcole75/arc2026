#!/usr/bin/env bash
set -Eeuo pipefail

# Queue exactly one preregistered ARC-2 skill-v1 A/B experiment behind the
# exact OPSD curve service. This is an explicit service chain: it waits for
# the named OPSD arm and its two independent completion markers, never for
# generic GPU idleness. The launcher repeats a final process check at the
# handoff and fails closed if an evaluator/trainer is still active.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v1-disjoint8-ab-retry1-20260829
launcher=$bundle/scripts/launch_gh200a_qwen38_arc2_skill_v1_disjoint8_ab_20260829.sh
opsd_service=arc-gh200a-qwen38-opsd-curve-seed20260829-20260829.service
opsd_root=$repo/eval_out/qwen38_bf16_opsd_curve_seed20260829_dev8_5_15_50_gh200a_20260829
control_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_control_c4_gh200a_20260829
skill_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_skill_c4_gh200a_20260829
queue_lock=$repo/eval_out/.gh200a-arc2-skill-v1-disjoint8-ab-queue.lock
queue_state=$repo/eval_out/qwen38_arc2_skill_v1_disjoint8_ab.queue_state

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 9>"$queue_lock"
if ! flock -n 9; then
  say 'skill-v1 A/B queue lock is held; refusing duplicate waiter' >&2
  exit 11
fi

[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -x "$launcher" ]]

# A prior launch creates either arm root. Do not resume or overwrite a
# partially-created A/B experiment from this queue service.
[[ ! -e "$control_root" ]]
[[ ! -e "$skill_root" ]]

printf 'status=queued\nopsd_service=%s\nopsd_root=%s\nqueued_at=%s\n' \
  "$opsd_service" "$opsd_root" "$(date -Is)" >"$queue_state"

queue_failed() {
  rc=$?
  printf 'status=failed\nrc=%s\nfailed_at=%s\n' "$rc" "$(date -Is)" >"$queue_state" 2>/dev/null || true
  exit "$rc"
}
fail_queue() {
  rc=$1
  printf 'status=failed\nrc=%s\nfailed_at=%s\n' "$rc" "$(date -Is)" >"$queue_state" 2>/dev/null || true
  exit "$rc"
}
trap queue_failed ERR

say "waiting for exact OPSD predecessor unit $opsd_service"
while systemctl --user is-active --quiet "$opsd_service"; do
  sleep 10
done

say 'requiring exact OPSD audit and queue completion markers'
# AUDIT_COMPLETE is intentionally a zero-byte touch marker in the OPSD
# finalizer, so require existence rather than nonzero length for both markers.
while ! [[ -e "$opsd_root/AUDIT_COMPLETE" && -e "$opsd_root/QUEUE_COMPLETE" ]]; do
  if systemctl --user is-failed --quiet "$opsd_service"; then
    say "OPSD predecessor service failed before completion: $opsd_service" >&2
    fail_queue 15
  fi
  if [[ -e "$opsd_root/QUEUE_FAILED" ]]; then
    say "OPSD predecessor failed before completion: $opsd_root" >&2
    fail_queue 14
  fi
  sleep 10
done

# This is deliberately one final fail-closed check, not an idle waiter. It
# prevents a duplicate launch if an unrelated evaluator/trainer is active at
# the exact handoff while preserving the explicit OPSD -> skill-v1 chain.
if pgrep -f '/scripts/run_nvarc_opencode_fallback.py' >/dev/null \
  || pgrep -f '/scripts/orchestrate_opencode_experiment_queue.py' >/dev/null \
  || pgrep -f '/scripts/train_qwen35_arc_opsd_lora.py' >/dev/null \
  || pgrep -f '/scripts/eval_qwen38_opsd_merged_adapter_dev8.py' >/dev/null; then
  say 'another evaluator/trainer is active at handoff; refusing skill-v1 launch' >&2
  printf 'status=failed\nreason=active_process_at_handoff\nfailed_at=%s\n' "$(date -Is)" >"$queue_state"
  exit 13
fi

printf 'status=handoff_ready\nopsd_service=%s\nopsd_root=%s\nhandoff_at=%s\n' \
  "$opsd_service" "$opsd_root" "$(date -Is)" >"$queue_state"
say 'OPSD is audited and complete; launching skill-v1 A/B exactly once'
exec "$launcher"
