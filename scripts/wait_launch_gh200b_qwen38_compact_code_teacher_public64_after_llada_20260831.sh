#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-compact-code-teacher-public64-20260831
launcher=$bundle/scripts/launch_gh200b_qwen38_compact_code_teacher_public64_20260831.sh
predecessor=arc-gh200b-architects-llada-nvarc-v2-continue200-retry2b-20260831.service
predecessor_root=/home/ubuntu/arc2026/eval_out/architects_llada_nvarc_v2_continue200_confirm15_gh200b_retry2_20260831
queue_root=/home/ubuntu/arc2026/eval_out/qwen38_compact_code_teacher_public64_after_llada_queue_20260831
container=qwen38-nvfp4-opencode-taskgroup-c30
deadline=$(( $(date +%s) + 9000 ))

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
mkdir -p "$queue_root"
printf 'waiter_pid=%s\nstarted_at=%s\npredecessor=%s\n' \
  "$BASHPID" "$(date -Is)" "$predecessor" >"$queue_root/QUEUE_STARTED"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)

while [[ "$(systemctl is-active "$predecessor" 2>/dev/null || true)" == active ]]; do
  if (( $(date +%s) >= deadline )); then
    printf 'timed_out_at=%s\n' "$(date -Is)" >"$queue_root/QUEUE_FAILED"
    exit 31
  fi
  sleep 20
done

if [[ -e "$predecessor_root/COMPLETE" ]]; then
  predecessor_status=complete
elif [[ -e "$predecessor_root/FAILED" ]]; then
  predecessor_status=failed
else
  printf 'missing_terminal_marker_at=%s\n' "$(date -Is)" >"$queue_root/QUEUE_FAILED"
  exit 32
fi

for _ in $(seq 1 240); do
  if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}' 2>/dev/null || true)" == true ]] \
    && curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}' 2>/dev/null || true)" != true ]] \
  || ! curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  printf 'vllm_not_restored_at=%s\n' "$(date -Is)" >"$queue_root/QUEUE_FAILED"
  exit 33
fi

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada' \
  '/scripts/run_codet5'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "handoff blocked by active process: $pattern" >&2
    printf 'active_process=%s\nfailed_at=%s\n' "$pattern" "$(date -Is)" >"$queue_root/QUEUE_FAILED"
    exit 34
  fi
done

printf 'handoff_at=%s\npredecessor_status=%s\n' "$(date -Is)" "$predecessor_status" >"$queue_root/HANDOFF_READY"
say "starting compact-code teacher public64 after predecessor=$predecessor_status"
exec /bin/bash "$launcher"
