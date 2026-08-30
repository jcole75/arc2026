#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_adaptive_two_pass_holdout8_c8_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-opencode-adaptive-two-pass-holdout8-20260829.html
settings=$repo/eval_out/qwen38_opencode_adaptive_two_pass_holdout8_dashboard_settings_20260829.json
reference=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-opencode-edr-richfeedback-rescue-holdout8-20260829.json
tasks=2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14

cd "$repo"
exec "$repo/.venv/bin/python" -u "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host ubuntu@192.222.50.245 \
  --records "$remote_root/records.json" \
  --final "$remote_root/final.records.json" \
  --pid "$remote_root/evaluator.pid" \
  --scratch-root "$remote_root/scratch" \
  --task-ids "$tasks" \
  --settings-json "$settings" \
  --reference-dashboard "$reference" \
  --output "$dashboard" \
  --refresh 10
