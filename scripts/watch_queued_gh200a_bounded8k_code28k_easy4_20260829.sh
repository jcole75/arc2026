#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_bounded8k_code28k_easy4_c4_gh200a_20260829
queue_unit=arc-gh200a-bounded8k-code28k-easy4-after-code30k-20260829.service

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "systemctl is-active --quiet '$queue_unit'"; then
    exit 0
  fi
  sleep 10
done

exec "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" \
  --records "$remote_root/records.json" \
  --final "$remote_root/records.json" \
  --pid "$remote_root/evaluator.pid" \
  --scratch-root "$remote_root/scratch" \
  --task-ids 332f06d7,53fb4810,7666fa5d,8f215267 \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-bounded8k-code28k-easy4-20260829 \
  --reference-dashboard /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-bounded8k-code30k-easy4-20260829.json \
  --refresh 10
