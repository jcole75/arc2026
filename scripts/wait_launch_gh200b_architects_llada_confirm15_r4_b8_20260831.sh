#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/architects-llada-confirm15-r4-b8-20260831
launcher=$bundle/scripts/launch_gh200b_architects_llada_confirm15_r4_b8_20260831.sh
predecessor_unit=arc-gh200b-qwen38-second-attempt-confirm15-stage1200-unmodified2-20260831.service
predecessor_status=/home/ubuntu/arc2026/eval_out/qwen38_second_attempt_confirm15_stage1200_unmodified2_20260831.status

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
say 'waiting for the exact OpenCode predecessor to release GH200B'
while systemctl --user is-active --quiet "$predecessor_unit"; do sleep 15; done
for _ in $(seq 1 120); do
  if [[ -s "$predecessor_status" ]] && \
     ! pgrep -af '/scripts/run_nvarc_opencode_fallback\.py|/scripts/orchestrate_opencode_experiment_queue\.py|/scripts/train_qwen|/scripts/run_codet5|/scripts/run_architects_llada_holdout\.py' >/dev/null; then
    break
  fi
  sleep 5
done
[[ -s "$predecessor_status" ]]
if pgrep -af '/scripts/run_nvarc_opencode_fallback\.py|/scripts/orchestrate_opencode_experiment_queue\.py|/scripts/train_qwen|/scripts/run_codet5|/scripts/run_architects_llada_holdout\.py' >/dev/null; then
  say 'predecessor did not drain within the bounded wait' >&2
  exit 17
fi
say 'OpenCode predecessor drained; starting the frozen LLaDA confirm15 screen'
exec timeout --signal=TERM --kill-after=60 1800 /bin/bash "$launcher"
