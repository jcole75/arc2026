#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/architects-llada-ttt-curve-confirm15-20260831
launcher=$bundle/scripts/launch_gh200b_architects_llada_ttt_curve_confirm15_20260831.sh
predecessor_unit=arc-gh200b-architects-llada-ttt-curve-easy4-after-control-20260831.service
predecessor_root=/home/ubuntu/arc2026/eval_out/architects_llada_ttt_curve_easy4_r4_b8_gh200b_20260831

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
say 'waiting for the audited LLaDA easy4 TTT curve to release GH200B'
while systemctl --user is-active --quiet "$predecessor_unit"; do sleep 15; done
for _ in $(seq 1 120); do
  if [[ -e "$predecessor_root/COMPLETE" ]] && \
     ! pgrep -af '/scripts/run_nvarc_opencode_fallback\.py|/scripts/orchestrate_opencode_experiment_queue\.py|/scripts/train_qwen|/scripts/run_codet5|/scripts/run_architects_llada_holdout\.py|/scripts/run_architects_llada_ttt_curve\.py' >/dev/null; then
    break
  fi
  if [[ -e "$predecessor_root/FAILED" ]]; then
    say 'LLaDA easy4 TTT predecessor failed; refusing automatic confirm15 handoff' >&2
    exit 13
  fi
  sleep 5
done
[[ -e "$predecessor_root/COMPLETE" ]]
if pgrep -af '/scripts/run_nvarc_opencode_fallback\.py|/scripts/orchestrate_opencode_experiment_queue\.py|/scripts/train_qwen|/scripts/run_codet5|/scripts/run_architects_llada_holdout\.py|/scripts/run_architects_llada_ttt_curve\.py' >/dev/null; then
  say 'LLaDA easy4 TTT predecessor did not drain within the bounded wait' >&2
  exit 17
fi
say 'easy4 TTT curve drained; starting original-style LLaDA confirm15 TTT curve'
exec timeout --signal=TERM --kill-after=60 4200 /bin/bash "$launcher"
