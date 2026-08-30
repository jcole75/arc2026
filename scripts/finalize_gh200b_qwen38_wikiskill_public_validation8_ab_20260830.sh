#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_control=/home/ubuntu/arc2026/eval_out/qwen38_wikiskill_public_validation8_control_c4_gh200b_20260830
remote_treatment=/home/ubuntu/arc2026/eval_out/qwen38_wikiskill_public_validation8_treatment_c4_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1200_dev15_c8_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
control_dashboard=$dashboard_dir/grouped-gh200b-qwen38-wikiskill-public-validation8-control-20260830
treatment_dashboard=$dashboard_dir/grouped-gh200b-qwen38-wikiskill-public-validation8-treatment-20260830
plan=$repo/docs/experiments/qwen38_wikiskill_public_validation8_ab_plan_20260830.json
panel=$repo/docs/experiments/qwen38_wikiskill_public_validation8_panel_20260830.json
control_settings=$repo/eval_out/qwen38_wikiskill_public_validation8_control_dashboard_settings_20260830.json
treatment_settings=$repo/eval_out/qwen38_wikiskill_public_validation8_treatment_dashboard_settings_20260830.json
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
control_dashboard_unit=arc-dashboard-gh200b-qwen38-wikiskill-public-validation8-control-20260830.service
treatment_dashboard_unit=arc-dashboard-gh200b-qwen38-wikiskill-public-validation8-treatment-20260830.service
tasks=00576224,007bbfb7,009d5c81,00d62c1b,00dbd492,017c7c7b,025d127b,03560426

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" ]]
[[ -e "$predecessor/AUDIT_COMPLETE" ]]
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == 9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9 ]]

say 'waiting for both frozen public WikiSkill validation8 generation arms'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_control/GENERATION_COMPLETE' && test -f '$remote_treatment/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_control/FAILED' || test -e '$remote_treatment/FAILED'"; then
    say 'one WikiSkill generation arm failed; preserving vLLM and both remote roots' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-wikiskill-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/control/run" "$work/treatment/run"
rsync -a --checksum --protect-args "$host:$remote_control/" "$work/control/run/"
rsync -a --checksum --protect-args "$host:$remote_treatment/" "$work/treatment/run/"
mkdir -p "$work/process_layer"
cp -a --reflink=auto eval_out/arc2_wikiskill_public_process_v1_20260830/. \
  "$work/process_layer/"
cp --reflink=auto "$plan" "$panel" "$control_settings" "$treatment_settings" \
  scripts/build_arc2_wikiskill_process_layer.py \
  scripts/launch_gh200b_qwen38_wikiskill_public_validation8_ab_20260830.sh \
  scripts/wait_launch_gh200b_qwen38_wikiskill_public_validation8_after_standard_20260830.sh \
  scripts/finalize_gh200b_qwen38_wikiskill_public_validation8_ab_20260830.sh \
  scripts/compare_qwen38_wikiskill_public_validation8.py \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py scripts/audit_arc2_skill_v2_code.py \
  "$work/"

for arm in control treatment; do
  .venv/bin/python scripts/independent_rescore_opencode_records.py \
    --records "$work/$arm/run/final.records.json" --solutions "$solutions" \
    --output "$work/$arm/independent_score.json"
  set +e
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$work/$arm/run/final.records.json" --challenges "$challenges" \
    --scratch-root "$work/$arm/run/scratch" --runtime-tool "$runtime_tool" \
    --output "$work/$arm/sandbox_audit.json"
  sandbox_rc=$?
  .venv/bin/python scripts/audit_arc2_skill_v2_code.py \
    --records "$work/$arm/run/final.records.json" --challenges "$challenges" \
    --panel-manifest "$panel" --panel dev \
    --output "$work/$arm/static_protocol_audit.json" >/dev/null
  static_rc=$?
  set -e
  printf '%s\n' "$sandbox_rc" >"$work/$arm/sandbox_audit_exit.txt"
  printf '%s\n' "$static_rc" >"$work/$arm/static_protocol_audit_exit.txt"
  python3 - "$work/$arm/independent_score.json" "$work/$arm/sandbox_audit.json" \
    "$work/$arm/static_protocol_audit.json" "$sandbox_rc" "$static_rc" <<'PY'
import json
import sys

score, sandbox, static = [json.load(open(path)) for path in sys.argv[1:4]]
sandbox_rc, static_rc = map(int, sys.argv[4:6])
required = {
    "task_count": 8,
    "query_count": 8,
    "protocol_clean_tasks": 8,
    "successful_forbidden_executions": 0,
}
for key, expected in required.items():
    if score.get(key) != expected:
        raise SystemExit(f"terminal score mismatch {key}: {score.get(key)} != {expected}")
if sandbox_rc or static_rc or not sandbox.get("clean") or not static.get("clean"):
    raise SystemExit("sandbox/static audit failed")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("successful forbidden execution")
PY
done

.venv/bin/python scripts/compare_qwen38_wikiskill_public_validation8.py \
  --control-score "$work/control/independent_score.json" \
  --treatment-score "$work/treatment/independent_score.json" \
  --control-records "$work/control/run/final.records.json" \
  --treatment-records "$work/treatment/run/final.records.json" \
  --output "$work/comparison.json"

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/control/run/final.records.json" --final "$work/control/run/submission.json" \
  --scratch-root "$work/control/run/scratch" --challenges "$challenges" \
  --solutions "$solutions" --task-ids "$tasks" --output "$control_dashboard.html" \
  --settings-json "$control_settings" --once
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/treatment/run/final.records.json" --final "$work/treatment/run/submission.json" \
  --scratch-root "$work/treatment/run/scratch" --challenges "$challenges" \
  --solutions "$solutions" --task-ids "$tasks" --output "$treatment_dashboard.html" \
  --settings-json "$treatment_settings" --once
cp --reflink=auto "$control_dashboard.html" "$control_dashboard.json" \
  "$treatment_dashboard.html" "$treatment_dashboard.json" "$work/"
systemctl --user stop "$control_dashboard_unit" "$treatment_dashboard_unit" 2>/dev/null || true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

for arm in control treatment; do
  if [[ -d "$work/$arm/run/scratch" ]]; then
    tar -C "$work/$arm/run" -czf "$work/$arm/run/scratch.tar.gz" scratch
    rm -rf -- "$work/$arm/run/scratch"
  fi
done
touch "$work/AUDIT_COMPLETE"
manifest=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_control/AUDIT_COMPLETE'; printf '%s\n' \"\$(date -Is)\" >'$remote_treatment/AUDIT_COMPLETE'"
say "immutable paired public WikiSkill archive complete: $archive"
