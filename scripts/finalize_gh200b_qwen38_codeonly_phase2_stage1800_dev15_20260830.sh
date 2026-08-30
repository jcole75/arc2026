#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_codeonly_phase2_stage1800_dev15_c8_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_codeonly_phase2_stage1800_dev15_c8_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-codeonly-phase2-stage1800-dev15-20260830.html
plan=$repo/docs/experiments/qwen38_codeonly_phase2_stage1800_dev15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
dashboard_settings=$repo/eval_out/qwen38_codeonly_phase2_stage1800_dev15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
control_score=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage1800_holdout15_c8_gh200a_20260829/independent_score.json
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$control_score" ]]

say 'waiting for the dev15 stage-1800 evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_root/GENERATION_COMPLETE' || test -f '$remote_root/STOPPED_EARLY.json'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'dev15 stage-1800 generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-codeonly-stage1800-dev15-finalize.XXXXXX)
archive_stage=
cleanup() {
  if [[ -n "${work:-}" && -d "$work" ]]; then rm -rf -- "$work"; fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then rm -rf -- "$archive_stage"; fi
}
trap cleanup EXIT

mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$control_score" \
  scripts/launch_gh200b_qwen38_codeonly_phase2_stage1800_dev15_20260830.sh \
  scripts/wait_launch_gh200b_qwen38_codeonly_phase2_stage1800_dev15_20260830.sh \
  scripts/finalize_gh200b_qwen38_codeonly_phase2_stage1800_dev15_20260830.sh \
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
python3 - "$work/independent_score.json" "$work/sandbox_audit.json" "$work/static_protocol_audit.json" "$control_score" "$work/replication_summary.json" "$work/run/STOPPED_EARLY.json" <<'PY'
import json, os, sys
score=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3])); control=json.load(open(sys.argv[4]))
stopped_early=os.path.exists(sys.argv[6])
expected={"successful_forbidden_executions":0}
if stopped_early:
    if not (8 <= score.get("task_count",0) < 15):
        raise SystemExit(f"stop-gated task count outside [8,15): {score.get('task_count')}")
    expected["protocol_clean_tasks"]=score["task_count"]
else:
    expected.update({"task_count":15,"query_count":25,"protocol_clean_tasks":15})
for key,value in expected.items():
    if score.get(key) != value:
        raise SystemExit(f"dev15 stage1800 audit failed {key}: {score.get(key)} != {value}")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("sandbox audit found successful forbidden access")
if (sandbox.get("workspace_audit") or {}).get("issue_count",0) != 0:
    raise SystemExit("sandbox workspace audit found an issue")
if not (sandbox.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("runtime tool audit is not clean")
if static.get("successful_forbidden_execution_count") not in (0, None):
    raise SystemExit("static audit found successful forbidden execution")
def arm_summary(payload):
    wall=payload.get("orchestrator_wall_seconds")
    points=payload["official_top2_points"]
    return {
        "official_top2_points":points,
        "strict_top2_points":payload["strict_top2_points"],
        "fully_solved_tasks_top2":payload["fully_solved_tasks_top2"],
        "wall_seconds":wall,
        "official_top2_points_per_hour":points * 3600.0 / wall if wall else None,
    }
summary={
    "protocol":"qwen38-codeonly-phase2-stage1800-dev15-replication-v1",
    "stopped_early":stopped_early,
    "dev15":arm_summary(score),
    "confirm15_reference":arm_summary(control),
    "promotion_gate":{
        "within_one_official_point_of_confirm_reference":score["official_top2_points"] >= control["official_top2_points"] - 1.0,
        "all_protocol_checks_clean":True,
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
say "immutable dev15 stage-1800 archive complete: $archive"
