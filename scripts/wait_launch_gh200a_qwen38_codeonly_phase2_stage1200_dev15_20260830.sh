#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.50.245
predecessor=/home/ubuntu/arc2026/eval_out/qwen38_primary_preserving_second_attempt_confirm15_stage1200_c8_gh200a_20260830
bundle=/home/ubuntu/arc2026-staged/qwen38-codeonly-phase2-stage1200-dev15-20260830
launcher=$bundle/scripts/launch_gh200a_qwen38_codeonly_phase2_stage1200_dev15_20260830.sh
next_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_codeonly_phase2_stage1200_dev15_c8_gh200a_20260830
unit=arc-gh200a-qwen38-codeonly-phase2-stage1200-dev15-20260830.service

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$predecessor/AUDIT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$predecessor/FAILED'"; then
    echo 'predecessor failed before its independent audit' >&2
    exit 13
  fi
  sleep 20
done

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$next_root'
  (cd '$bundle' && sha256sum -c SHA256SUMS >/dev/null)
  ! pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' | grep -v 'pgrep -af' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  sudo systemd-run --unit='$unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=90 /bin/bash '$launcher'
"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$next_root/evaluator.pid'"; do
  sleep 2
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  systemctl is-active --quiet '$unit'
  test ! -e '$next_root/FAILED'
  pgrep -af 'run_nvarc_opencode_fallback.py' | grep -F '$next_root' >/dev/null
"
systemd-run --user \
  --unit=arc-dashboard-gh200a-codeonly-phase2-stage1200-dev15-20260830 \
  --collect \
  /home/jcole75/arc2026/.venv/bin/python \
  /home/jcole75/arc2026/scripts/watch_arc_taskgroup_dashboard.py \
  --host "$host" \
  --records "$next_root/records.json" \
  --final "$next_root/submission.json" \
  --pid "$next_root/evaluator.pid" \
  --scratch-root "$next_root/scratch" \
  --challenges /home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --solutions /home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json \
  --task-ids 16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-codeonly-phase2-stage1200-dev15-20260830.html \
  --settings-json "$next_root/dashboard_settings.json" \
  --refresh 15
printf 'launched %s on %s\n' "$unit" "$host"
