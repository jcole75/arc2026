#!/usr/bin/env bash
set -Eeuo pipefail

# Queue exactly one adaptive canary behind the currently running A arm.  This
# process owns a lock for its entire lifetime, so a second queue or a manual
# launch cannot create a duplicate evaluator.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-adaptive-two-pass-holdout8-20260829
root=$repo/eval_out/qwen38_27b_nvfp4_opencode_adaptive_two_pass_holdout8_c8_gh200a_20260829
predecessor=arc-gh200a-opencode-edr-norescue-holdout8-20260829.service
launcher=$bundle/scripts/launch_gh200a_opencode_adaptive_two_pass_holdout8_20260829.sh
queue_lock=$repo/eval_out/.gh200a-opencode-adaptive-two-pass-queue.lock
tasks=2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 9>"$queue_lock"
if ! flock -n 9; then
  say 'adaptive queue lock is held; refusing duplicate queue service' >&2
  exit 11
fi

[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -x "$launcher" ]]

if [[ -e "$root" ]]; then
  leftovers=$(find "$root" -mindepth 1 -maxdepth 1 \
    ! -name QUEUED ! -name QUEUE_PROVENANCE.txt -print -quit)
  if [[ -n "$leftovers" ]]; then
    say "adaptive root is not a fresh queued root; refusing duplicate: $root" >&2
    exit 12
  fi
else
  mkdir -p "$root"
fi
printf '%s\n' "$(date -Is) queued behind $predecessor" >"$root/QUEUED"
printf 'tasks=%s\nmode=adaptive_two_pass\nfirst=medium/900s\nsecond=xhigh/900s\n' "$tasks" \
  >"$root/QUEUE_PROVENANCE.txt"

# Leave a durable terminal marker if a prelaunch validation fails.  The host
# finalizer uses this marker instead of waiting forever on a queue that can no
# longer launch.  The trap is installed only after the queued root exists.
queue_failed() {
  rc=$?
  printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/QUEUE_FAILED" 2>/dev/null || true
  exit "$rc"
}
trap queue_failed ERR

say "waiting for predecessor $predecessor to become terminal"
while systemctl --user is-active --quiet "$predecessor"; do
  sleep 10
done

# Do not wait on a generic "GPU idle" condition here: a later experiment
# service must not be able to race this explicit predecessor chain.  The
# launcher performs one atomic handoff-time process check and fails closed if
# another evaluator is already active.
say 'predecessor is terminal; handing off to the adaptive launcher'
exec "$launcher"
