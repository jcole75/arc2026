#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_primary_preserving_second_attempt_dev15_c8_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_primary_preserving_second_attempt_dev15_c8_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-primary-preserving-second-attempt-dev15-20260830.html
plan=$repo/docs/experiments/qwen38_second_attempt_dev15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
baseline=$repo/eval_out/qwen38_double_luna_dev15_prepared/baseline_primary_submission.json
baseline_manifest=$repo/eval_out/qwen38_double_luna_dev15_prepared/baseline_primary_manifest.json
dashboard_settings=$repo/eval_out/qwen38_second_attempt_dev15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ -d /media/jcole75/8T/arc2026-runs ]]
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]

say 'waiting for the dev15 second-attempt evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'dev15 second-attempt generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

staging=$(mktemp -d /media/jcole75/8T/arc2026-runs/.qwen38-second-attempt-dev15.partial.XXXXXX)
cleanup() {
  if [[ -n "${staging:-}" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
mkdir -p "$staging/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$staging/run/"
cp --reflink=auto "$plan" "$panel" "$baseline" "$baseline_manifest" "$dashboard_settings" \
  scripts/prepare_qwen38_second_attempt_dev15_20260830.py \
  scripts/launch_gh200b_qwen38_second_attempt_dev15_20260830.sh \
  scripts/finalize_gh200b_qwen38_second_attempt_dev15_20260830.sh \
  "$staging/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$staging/run/final.records.json" \
  --solutions "$solutions" \
  --output "$staging/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$staging/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$staging/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$staging/sandbox_audit.json"
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$staging/run/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --panel dev \
  --output "$staging/static_protocol_audit.json" >/dev/null

.venv/bin/python - \
  "$baseline" "$staging/run/submission.json" "$baseline_manifest" \
  "$staging/run/final.records.json" "$staging/independent_score.json" \
  "$staging/sandbox_audit.json" "$staging/static_protocol_audit.json" \
  "$panel" "$solutions" "$staging/comparison.json" <<'PY'
import json
import math
import sys

(
    baseline_path, final_path, manifest_path, records_path, score_path,
    sandbox_path, static_path, panel_path, solutions_path, output_path,
) = sys.argv[1:]
baseline = json.load(open(baseline_path, encoding="utf-8"))
final = json.load(open(final_path, encoding="utf-8"))
manifest = json.load(open(manifest_path, encoding="utf-8"))
records_payload = json.load(open(records_path, encoding="utf-8"))
score = json.load(open(score_path, encoding="utf-8"))
sandbox = json.load(open(sandbox_path, encoding="utf-8"))
static = json.load(open(static_path, encoding="utf-8"))
panel = json.load(open(panel_path, encoding="utf-8"))
solutions = json.load(open(solutions_path, encoding="utf-8"))
task_ids = [str(value) for value in panel["dev_task_ids"]]
candidate_keys = {(row["task_id"], row["test_index"]) for row in manifest["candidates"]}
missing_keys = {(row["task_id"], row["test_index"]) for row in manifest["missing_primary"]}

for task_id in task_ids:
    if len(final[task_id]) != len(baseline[task_id]):
        raise SystemExit(f"final query count drift: {task_id}")
    for test_index, (before, after) in enumerate(zip(baseline[task_id], final[task_id], strict=True)):
        key = (task_id, test_index)
        if key in candidate_keys and before["attempt_1"] != after["attempt_1"]:
            raise SystemExit(f"frozen attempt_1 changed: {task_id}/{test_index}")
        if key in missing_keys and before["attempt_1"] != [[0]]:
            raise SystemExit(f"missing-primary contract drift: {task_id}/{test_index}")

def score_submission(submission):
    task_rows=[]; points1=points2=0.0; query1=query2=0; exact1=[]; exact2=[]
    for task_id in task_ids:
        truth=solutions[task_id]; predicted=submission[task_id]
        hits1=[]; hits2=[]
        for row, expected in zip(predicted, truth, strict=True):
            hit1=row.get("attempt_1")==expected
            hit2=hit1 or row.get("attempt_2")==expected
            hits1.append(hit1); hits2.append(hit2)
        p1=sum(hits1)/len(hits1); p2=sum(hits2)/len(hits2)
        points1+=p1; points2+=p2; query1+=sum(hits1); query2+=sum(hits2)
        if all(hits1): exact1.append(task_id)
        if all(hits2): exact2.append(task_id)
        task_rows.append({"task_id":task_id,"top1_points":p1,"top2_points":p2,"query_top1":sum(hits1),"query_top2":sum(hits2)})
    return {
        "official_top1_points":points1,"official_top2_points":points2,
        "official_task_macro_top1":points1/len(task_ids),"official_task_macro_top2":points2/len(task_ids),
        "query_top1":query1,"query_top2":query2,"query_count":25,
        "fully_solved_tasks_top1":len(exact1),"fully_solved_tasks_top2":len(exact2),
        "exact_top1_task_ids":exact1,"exact_top2_task_ids":exact2,"tasks":task_rows,
    }

before = score_submission(baseline)
after = score_submission(final)
lost = sorted(set(before["exact_top2_task_ids"]) - set(after["exact_top2_task_ids"]))
gained = sorted(set(after["exact_top2_task_ids"]) - set(before["exact_top2_task_ids"]))
checks = {
    "task_count": score.get("task_count") == 15,
    "query_count": score.get("query_count") == 25,
    "protocol_clean_tasks": score.get("protocol_clean_tasks") == 15,
    "zero_successful_forbidden_executions": score.get("successful_forbidden_executions") == 0,
    "complete_task_timing": score.get("task_time_complete") is True,
    "sandbox_clean": sandbox.get("clean") is True,
    "static_protocol_clean": static.get("clean") is True,
    "primary_preserved": True,
    "no_fully_solved_primary_lost": not lost,
}
wall=float(score.get("orchestrator_wall_seconds") or 0.0)
delta=after["official_top2_points"]-before["official_top2_points"]
comparison={
    "status":"audited" if all(checks.values()) else "audit_failed",
    "checks":checks,"baseline":before,"final_hybrid":after,
    "delta_official_top2_points":delta,
    "gained_fully_solved_task_ids":gained,"lost_fully_solved_task_ids":lost,
    "generation_wall_seconds":wall,
    "added_official_points_per_generation_hour":delta*3600/wall if wall else None,
    "added_fully_solved_tasks_per_generation_hour":len(gained)*3600/wall if wall else None,
    "promotion_eligible":all(checks.values()) and delta>0 and not lost,
    "label_safe_generation":True,
}
json.dump(comparison,open(output_path,"w",encoding="utf-8"),indent=2,sort_keys=True)
open(output_path,"a",encoding="utf-8").write("\n")
print(json.dumps(comparison,indent=2,sort_keys=True))
raise SystemExit(0 if all(checks.values()) else 1)
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records "$staging/run/final.records.json" \
  --final "$staging/run/submission.json" \
  --scratch-root "$staging/run/scratch" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --output "$dashboard" \
  --settings-json "$dashboard_settings" \
  --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$staging/"

touch "$staging/AUDIT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable dev15 second-attempt archive complete: $archive"
