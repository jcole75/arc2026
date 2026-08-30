#!/usr/bin/env bash
set -euo pipefail

profile=${1:?usage: archive_gh200_second15_control_20260828.sh A|B}
repo=/home/jcole75/arc2026
archive_parent=/media/jcole75/8T/arc2026-runs
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

case "$profile" in
  A)
    host=192.222.50.245
    expected_pid=3746822
    expected_starttime=521324851
    remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15b_hostA_20260828
    experiment=codeonly_xhigh_pre32k_holdout15b
    archive_name=gh200a-qwen38-27b-codeonly-xhigh-pre32k-c8-holdout15b-20260828
    ;;
  B)
    host=192.222.56.189
    expected_pid=249655
    expected_starttime=516420148
    remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_medium_pre32k_c8_holdout15b_hostB_20260828
    experiment=medium_pre32k_holdout15b
    archive_name=gh200b-qwen38-27b-medium-pre32k-c8-holdout15b-20260828
    ;;
  *)
    echo "profile must be A or B" >&2
    exit 2
    ;;
esac

archive_dir=$archive_parent/$archive_name
[[ ! -e "$archive_dir" ]] || {
  echo "archive target already exists: $archive_dir" >&2
  exit 1
}

echo "[$(date -Is)] waiting for exact $profile second-half control"
while ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@$host" \
  "test -r /proc/$expected_pid/stat && test \"\$(awk '{print \$22}' /proc/$expected_pid/stat)\" = '$expected_starttime'"; do
  sleep 20
done
if ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@$host" "test -e /proc/$expected_pid"; then
  echo "PID identity changed while exact control path is still occupied" >&2
  exit 1
fi

ssh -o BatchMode=yes "ubuntu@$host" python3 - "$remote_root/orchestrator.state.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in (state.get("jobs") or {}).values()]
if len(statuses) != 15 or any(status != "complete" for status in statuses):
    raise SystemExit(f"control is not naturally terminal: {statuses}")
print("verified naturally terminal 15/15 control")
PY

stage=$(mktemp -d "$archive_parent/.${archive_name}.staging.XXXXXX")
run_dir=$stage/$(basename "$remote_root")
mkdir -p "$run_dir" "$stage/provenance"
rsync -a --protect-args "ubuntu@$host:$remote_root/" "$run_dir/"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/src/modules/arc_tools.py" \
  "$stage/provenance/arc_tools.runtime.py"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/scripts/run_nvarc_opencode_fallback.py" \
  "$stage/provenance/run_nvarc_opencode_fallback.py"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/scripts/orchestrate_opencode_experiment_queue.py" \
  "$stage/provenance/orchestrate_opencode_experiment_queue.py"

records=$run_dir/$experiment/aggregate.records.json
state=$run_dir/orchestrator.state.json
python3 "$repo/scripts/independent_rescore_opencode_records.py" \
  --records "$records" \
  --solutions "$solutions" \
  --orchestrator-state "$state" \
  --output "$stage/independent_score.json"
python3 "$repo/scripts/audit_opencode_sandbox_run.py" \
  --records "$records" \
  --challenges "$challenges" \
  --scratch-root "$run_dir/$experiment" \
  --runtime-tool "$stage/provenance/arc_tools.runtime.py" \
  --output "$stage/independent_protocol_audit.json" >/dev/null

python3 - "$stage/independent_score.json" "$stage/independent_protocol_audit.json" "$stage/AUDIT.md" "$profile" "$host" <<'PY'
import json, pathlib, sys
score_path, audit_path, output_path, profile, host = sys.argv[1:]
score = json.load(open(score_path))
audit = json.load(open(audit_path))
workspace = audit.get("workspace_audit") or {}
if score.get("task_count") != 15 or score.get("query_count") != 25:
    raise SystemExit("score coverage mismatch")
if audit.get("clean") is not True or audit.get("task_count") != 15 or audit.get("record_count") != 25:
    raise SystemExit("protocol audit failed or coverage mismatch")
if workspace.get("checked_workspace_count") != 15:
    raise SystemExit("workspace audit coverage mismatch")
wall = float(score.get("orchestrator_wall_seconds") or 0)
exact = int(score.get("fully_solved_tasks_top2") or 0)
text = f"""# Independently audited second-half control

- Host: GH200{profile} (`ubuntu@{host}`)
- Coverage: 15 tasks / 25 queries
- Official task-macro top-1/top-2 points: {score['official_top1_points']}/{score['official_top2_points']} of 15
- Strict no-test-execution top-1/top-2 points: {score['strict_top1_points']}/{score['strict_top2_points']} of 15
- Fully solved tasks top-1/top-2: {score['fully_solved_tasks_top1']}/{score['fully_solved_tasks_top2']}
- Fully solved top-2 per hour: {exact * 3600 / wall if wall else 0.0:.6f}
- Orchestrator wall: {wall:.3f} seconds
- Query errors: {score['error_queries']}
- Protocol audit: PASS
- Checked isolated workspaces: {workspace['checked_workspace_count']}
- Successful forbidden accesses: {audit['tool_trace_audit']['successful_forbidden_count']}
"""
pathlib.Path(output_path).write_text(text)
PY

{
  sha256sum "$challenges" "$solutions"
  printf 'remote_host  ubuntu@%s\n' "$host"
  printf 'remote_root  %s\n' "$remote_root"
} >"$stage/PROVENANCE.txt"
(
  cd "$stage"
  sums_tmp=$(mktemp /tmp/arc-control-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
chmod -R a-w "$stage"
mv "$stage" "$archive_dir"
echo "[$(date -Is)] immutable audited control archive: $archive_dir"

