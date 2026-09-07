#!/usr/bin/env bash
set -Eeuo pipefail

predecessor=arc-gh200b-qwen38-vllm028-rswa-concurrency-frontier-20260831.service
predecessor_root=/home/ubuntu/arc2026/eval_out/qwen38_vllm028_rswa_concurrency_frontier_gh200b_20260831
launcher=/home/ubuntu/arc2026-staged/vllm028-qwen3next-rswa-20260831/run_gh200b_vllm028_qwen38_rswa_prodprofile_frontier_20260831.sh
deadline=$((SECONDS + 5400))

while sudo systemctl is-active --quiet "$predecessor"; do
  (( SECONDS < deadline ))
  sleep 10
done
test -f "$predecessor_root/BENCHMARK_COMPLETE"
test -f "$predecessor_root/PRODUCTION_RESTORED"
exec /bin/bash "$launcher"
