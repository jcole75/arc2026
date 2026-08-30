#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_nvfp4_65k_c4_confirm15_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_nvfp4_65k_c4_confirm15_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-qwen38-nvfp4-65k-c4-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_nvfp4_65k_c4_confirm15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_nvfp4_65k_c4_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
control_score=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage1800_holdout15_c8_gh200a_20260829/independent_score.json
dashboard_unit=arc-dashboard-gh200b-qwen38-nvfp4-65k-c4-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$control_score" ]]

say 'waiting for the NVFP4 65K/c4 evaluator to finish or stop-gate'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_root/GENERATION_COMPLETE' || test -f '$remote_root/STOPPED_EARLY.json'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'NVFP4 65K/c4 generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-nvfp4-65k-c4-finalize.XXXXXX)
archive_stage=
cleanup() {
  if [[ -n "${work:-}" && -d "$work" ]]; then rm -rf -- "$work"; fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then rm -rf -- "$archive_stage"; fi
}
trap cleanup EXIT

mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$control_score" \
  scripts/launch_gh200b_qwen38_nvfp4_65k_c4_confirm15_20260830.sh \
  scripts/finalize_gh200b_qwen38_nvfp4_65k_c4_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py \
  "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" \
  --solutions "$solutions" \
  --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$work/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
sandbox_audit_rc=$?
set -e
if [[ "$sandbox_audit_rc" -ne 0 && ! -e "$work/run/STOPPED_EARLY.json" ]]; then
  exit "$sandbox_audit_rc"
fi
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --panel dev \
  --output "$work/static_protocol_audit.json" >/dev/null
python3 - "$work/independent_score.json" "$work/sandbox_audit.json" "$work/static_protocol_audit.json" "$control_score" "$work/topology_comparison.json" "$work/run/STOPPED_EARLY.json" <<'PY'
import json, os, sys
score=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3])); control=json.load(open(sys.argv[4]))
stopped_early=os.path.exists(sys.argv[6])
if stopped_early:
    if not (8 <= score.get("task_count",0) < 15):
        raise SystemExit(f"stop-gated task count outside [8,15): {score.get('task_count')}")
else:
    if score.get("task_count") != 15 or score.get("query_count") != 25:
        raise SystemExit("full NVFP4 c4 run is incomplete")
if score.get("protocol_clean_tasks") != score.get("task_count"):
    raise SystemExit("not every completed task is protocol-clean")
if score.get("successful_forbidden_executions") != 0:
    raise SystemExit("independent scorer found forbidden execution")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("sandbox audit found successful forbidden access")
if (sandbox.get("workspace_audit") or {}).get("issue_count",0) != 0:
    raise SystemExit("sandbox workspace audit found an issue")
if not (sandbox.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("runtime tool audit is not clean")
if static.get("successful_forbidden_execution_count") not in (0,None):
    raise SystemExit("static audit found successful forbidden execution")
ids={row["task_id"] for row in score.get("tasks",[])}
matched=[row for row in control.get("tasks",[]) if row.get("task_id") in ids]
ref_official=sum(float(row.get("top2_points",0)) for row in matched)
ref_strict=sum(float(row.get("top2_points",0)) for row in matched if row.get("strict_admitted",False))
summary={
    "protocol":"qwen38-nvfp4-65k-c4-vs-c8-confirm15-v1",
    "stopped_early":stopped_early,
    "nvfp4_65k_c4":{
        "task_count":score["task_count"],
        "official_top2_points":score["official_top2_points"],
        "strict_top2_points":score["strict_top2_points"],
        "fully_solved_tasks_top2":score["fully_solved_tasks_top2"],
        "wall_seconds":score.get("orchestrator_wall_seconds"),
    },
    "matched_nvfp4_c8_reference":{
        "task_count":len(matched),
        "official_top2_points":ref_official,
        "strict_top2_points":ref_strict,
    },
    "gate":{
        "reference_minimum_met":ref_official >= 2.0,
        "official_ratio":score["official_top2_points"]/ref_official if ref_official else None,
        "strict_ratio":score["strict_top2_points"]/ref_strict if ref_strict else None,
        "stop_gate_triggered":stopped_early,
    },
}
json.dump(summary,open(sys.argv[5],"w"),indent=2,sort_keys=True)
print(json.dumps(summary,indent=2,sort_keys=True))
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records "$work/run/final.records.json" \
  --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --output "$dashboard" \
  --settings-json "$dashboard_settings" \
  --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true

# Preserve the complete, already-audited per-task workspace as one file so
# immutable archival on the NTFS volume does not stall on tiny-file writes.
if [[ -d "$work/run/scratch" ]]; then
  tar -C "$work/run" -czf "$work/run/scratch.tar.gz" scratch
  rm -rf -- "$work/run/scratch"
fi
touch "$work/AUDIT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
archive_stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$archive_stage/"
(cd "$archive_stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive_stage"
mv "$archive_stage" "$archive"
archive_stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable NVFP4 65K/c4 archive complete: $archive"
