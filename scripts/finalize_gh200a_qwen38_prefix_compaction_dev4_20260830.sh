#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_control=/home/ubuntu/arc2026/eval_out/qwen38_prefix_compaction_dev4_control_c4_gh200a_20260830
remote_candidate=/home/ubuntu/arc2026/eval_out/qwen38_prefix_compaction_dev4_candidate_c4_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_prefix_compaction_dev4_paired_gh200a_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
control_dashboard=$dashboard_dir/grouped-gh200a-qwen38-prefix-compaction-dev4-control-20260830
candidate_dashboard=$dashboard_dir/grouped-gh200a-qwen38-prefix-compaction-dev4-candidate-20260830
plan=$repo/docs/experiments/qwen38_prefix_compaction_dev4_plan_20260830.json
panel=$repo/docs/experiments/qwen38_prefix_compaction_dev4_panel_20260830.json
control_settings=$repo/eval_out/qwen38_prefix_compaction_dev4_control_dashboard_settings_20260830.json
candidate_settings=$repo/eval_out/qwen38_prefix_compaction_dev4_candidate_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
control_dashboard_unit=arc-dashboard-gh200a-qwen38-prefix-compaction-dev4-control-20260830.service
candidate_dashboard_unit=arc-dashboard-gh200a-qwen38-prefix-compaction-dev4-candidate-20260830.service
tasks=332f06d7,446ef5d2,581f7754,dd6b8c4b

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" ]]
[[ -e "$predecessor/AUDIT_COMPLETE" || -e "$predecessor/AUDIT_COMPLETE_WITH_EXCEPTIONS" ]]
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for both matched prefix-compaction dev4 generation arms'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_control/GENERATION_COMPLETE' && test -f '$remote_candidate/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_control/FAILED' || test -e '$remote_candidate/FAILED'"; then
    say 'one paired generation arm failed; preserving vLLM and both remote roots' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-prefix-compaction-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/control/run" "$work/candidate/run"
rsync -a --checksum --protect-args "$host:$remote_control/" "$work/control/run/"
rsync -a --checksum --protect-args "$host:$remote_candidate/" "$work/candidate/run/"
cp --reflink=auto "$plan" "$panel" "$control_settings" "$candidate_settings" \
  scripts/launch_gh200a_qwen38_prefix_compaction_dev4_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_prefix_compaction_dev4_after_standard_20260830.sh \
  scripts/finalize_gh200a_qwen38_prefix_compaction_dev4_20260830.sh \
  scripts/compare_qwen38_prefix_compaction_dev4.py \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py scripts/audit_arc2_skill_v2_code.py \
  "$work/"

for arm in control candidate; do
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
    "task_count": 4,
    "query_count": 7,
    "protocol_clean_tasks": 4,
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

.venv/bin/python scripts/compare_qwen38_prefix_compaction_dev4.py \
  --control-score "$work/control/independent_score.json" \
  --candidate-score "$work/candidate/independent_score.json" \
  --control-root "$work/control/run" --candidate-root "$work/candidate/run" \
  --output "$work/comparison.json"

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/control/run/final.records.json" --final "$work/control/run/submission.json" \
  --scratch-root "$work/control/run/scratch" --challenges "$challenges" \
  --solutions "$solutions" --task-ids "$tasks" --output "$control_dashboard.html" \
  --settings-json "$control_settings" --once
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/candidate/run/final.records.json" --final "$work/candidate/run/submission.json" \
  --scratch-root "$work/candidate/run/scratch" --challenges "$challenges" \
  --solutions "$solutions" --task-ids "$tasks" --output "$candidate_dashboard.html" \
  --settings-json "$candidate_settings" --once
cp --reflink=auto "$control_dashboard.html" "$control_dashboard.json" \
  "$candidate_dashboard.html" "$candidate_dashboard.json" "$work/"
systemctl --user stop "$control_dashboard_unit" "$candidate_dashboard_unit" 2>/dev/null || true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

for arm in control candidate; do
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
  "printf '%s\n' \"\$(date -Is)\" >'$remote_control/AUDIT_COMPLETE'; printf '%s\n' \"\$(date -Is)\" >'$remote_candidate/AUDIT_COMPLETE'"
say "immutable paired prefix-compaction archive complete: $archive"
