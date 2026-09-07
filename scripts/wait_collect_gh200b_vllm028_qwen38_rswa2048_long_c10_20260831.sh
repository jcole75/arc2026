#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.56.189
unit=arc-gh200b-qwen38-prefix-sliding-rswa2048-long-c10-20260831.service
collector=/home/jcole75/arc2026/scripts/collect_gh200b_vllm028_qwen38_rswa2048_long_c10_20260831.sh
archive=/media/jcole75/8T/arc2026-runs/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_20260831

[[ ! -e $archive ]]
while [[ $(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active '$unit' 2>/dev/null || true") == active ]]; do
  sleep 30
done
exec /bin/bash "$collector"
