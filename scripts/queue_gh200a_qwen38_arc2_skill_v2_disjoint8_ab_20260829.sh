#!/usr/bin/env bash
set -Eeuo pipefail

# Queue exactly one preregistered ARC-2 skill-v2 A/B experiment behind the
# exact OPSD curve service. This waiter is deliberately specific: it never
# treats generic GPU idleness as a predecessor, and it refuses to run while
# the invalid v1 waiter (or any evaluator/trainer) is present.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v2-disjoint8-ab-20260829
launcher=$bundle/scripts/launch_gh200a_qwen38_arc2_skill_v2_disjoint8_ab_20260829.sh
opsd_service=arc-gh200a-qwen38-opsd-curve-seed20260829-20260829.service
opsd_root=$repo/eval_out/qwen38_bf16_opsd_curve_seed20260829_dev8_5_15_50_gh200a_20260829
control_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_control_c4_gh200a_20260829
skill_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_skill_c4_gh200a_20260829
old_service=arc-gh200a-qwen38-arc2-skill-v1-disjoint8-ab-20260829.service
queue_lock=$repo/eval_out/.gh200a-arc2-skill-v2-disjoint8-ab-queue.lock
queue_state=$repo/eval_out/qwen38_arc2_skill_v2_disjoint8_ab.queue_state

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 9>"$queue_lock"
if ! flock -n 9; then
  say 'skill-v2 A/B queue lock is held; refusing duplicate waiter' >&2
  exit 11
fi

[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -x "$launcher" ]]
[[ ! -e "$control_root" ]]
[[ ! -e "$skill_root" ]]
[[ -e "$opsd_root/QUEUED" ]]
if [[ -e "$opsd_root/AUDIT_COMPLETE" || -e "$opsd_root/QUEUE_COMPLETE" || -e "$opsd_root/QUEUE_FAILED" ]]; then
  say 'OPSD predecessor root already has a terminal marker; refusing stale v2 queue' >&2
  exit 14
fi

# systemd keeps a stopped unit loaded in some configurations. Treat any
# loaded v1 unit as unsafe until it is genuinely absent, and also reject any
# stale v1 queue/launcher process. This check is intentionally read-only.
old_load_state=$(systemctl --user show "$old_service" --property=LoadState --value 2>/dev/null || true)
if [[ -n "$old_load_state" && "$old_load_state" != not-found ]]; then
  say "invalid skill-v1 waiter unit still exists (LoadState=$old_load_state); refusing v2 queue" >&2
  exit 13
fi
if pgrep -af '/scripts/(queue|launch)_gh200a_qwen38_arc2_skill_v1_disjoint8_ab' >/dev/null; then
  say 'invalid skill-v1 waiter/launcher process is still present; refusing v2 queue' >&2
  exit 13
fi

printf 'status=queued\nopsd_service=%s\nopsd_root=%s\npredecessor=OPSD\nqueued_at=%s\n' \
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
# AUDIT_COMPLETE is intentionally a zero-byte marker in the OPSD finalizer,
# so existence—not file size—is the required condition for both markers.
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

# One final, fail-closed handoff check. It is deliberately scoped to known
# evaluator/trainer command paths and does not stop whatever it finds.
for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen35_arc_opsd_lora\.py' \
  '/scripts/eval_qwen38_opsd_merged_adapter_dev8\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "another evaluator/trainer is active at handoff ($pattern); refusing v2 launch" >&2
    printf 'status=failed\nreason=active_process_at_handoff\nfailed_at=%s\n' "$(date -Is)" >"$queue_state"
    exit 16
  fi
done

printf 'status=handoff_ready\nopsd_service=%s\nopsd_root=%s\npredecessor=OPSD\nhandoff_at=%s\n' \
  "$opsd_service" "$opsd_root" "$(date -Is)" >"$queue_state"
say 'OPSD is audited and complete; launching skill-v2 A/B exactly once'
exec "$launcher"
