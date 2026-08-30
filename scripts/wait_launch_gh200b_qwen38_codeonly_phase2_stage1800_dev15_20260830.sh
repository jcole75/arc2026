#!/usr/bin/env bash
set -Eeuo pipefail

predecessor_pid=798356
predecessor_starttime=532202213
bundle=/home/ubuntu/arc2026-staged/qwen38-codeonly-phase2-stage1800-dev15-20260830
launch=$bundle/scripts/launch_gh200b_qwen38_codeonly_phase2_stage1800_dev15_20260830.sh
root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_codeonly_phase2_stage1800_dev15_c8_gh200b_20260830

(cd "$bundle" && sha256sum -c SHA256SUMS >/dev/null)
while [[ -r "/proc/$predecessor_pid/stat" ]]; do
  observed=$(awk '{print $22}' "/proc/$predecessor_pid/stat")
  [[ "$observed" == "$predecessor_starttime" ]] || {
    echo "predecessor PID was reused: $observed" >&2
    exit 1
  }
  sleep 20
done
[[ ! -e "$root" ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
exec "$launch"
