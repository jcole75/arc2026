#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
remote_root=/workspace/eval_out/qwen38_27b_gguf_q8_ctx16k_c7_codeonly_medium_matched7_vast_20260828
arm=gguf_q8_ctx16k_c7_codeonly_medium_matched7
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-vast-qwen38-gguf-q8-ctx16k-c7-codeonly-medium-matched7-20260828.html

exec /usr/bin/python3 -u "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host root@ssh5.vast.ai \
  --ssh-port 30186 \
  --remote-metrics-url http://127.0.0.1:8085/metrics \
  --records "$remote_root/$arm/aggregate.records.json" \
  --final "$remote_root/$arm/aggregate.final.json" \
  --pid "$remote_root/orchestrator.pid" \
  --scratch-root "$remote_root/$arm" \
  --settings-json /workspace/eval_out/dashboard_settings.json \
  --task-ids 221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d \
  --reference-dashboard /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-rolling-confirm15-pre32k-c15-20260827.json \
  --output "$dashboard" \
  --refresh 30
