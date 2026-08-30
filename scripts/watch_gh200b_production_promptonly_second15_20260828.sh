#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_production_xhigh_promptonly_stop_ctx16k_c8_second15_gh200b_20260828
experiment=production_xhigh_promptonly_stop_ctx16k_second15
output=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-production-xhigh-promptonly-stop-ctx16k-c8-second15-20260828.html
settings=/home/ubuntu/arc2026/eval_out/gh200b_production_promptonly_stop_second15_dashboard_settings_20260828.json
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c

cd "$repo"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 ubuntu@192.222.56.189 \
  "test -s '$remote_root/orchestrator.state.json'"; do
  sleep 10
done

exec .venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host ubuntu@192.222.56.189 \
  --records "$remote_root/$experiment/aggregate.records.json" \
  --final "$remote_root/$experiment/aggregate.records.json" \
  --pid "$remote_root/orchestrator.pid" \
  --scratch-root "$remote_root/$experiment" \
  --settings-json "$settings" \
  --task-ids "$tasks" \
  --output "$output" \
  --reference-dashboard /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-overnight-full30-pre32k-c8-20260827.json \
  --refresh 10
