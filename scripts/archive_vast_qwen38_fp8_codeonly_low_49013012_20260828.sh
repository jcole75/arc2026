#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
archive_parent=/media/jcole75/8T/arc2026-runs
archive_name=vast49013012-qwen38-fp8-tp2-nomtp-codeonly-low-promptonly-16k-c8-holdout15-20260828
archive_dir=$archive_parent/$archive_name
host=root@185.101.222.16
port=17358
key=/home/jcole75/.ssh/vast_ai_ed25519
remote_root=/workspace/eval_out/qwen38_fp8_tp2_nocustomar_nomtp_codeonly_low_promptonly_16k_c8_holdout15_v3_vast49013012_20260828
remote_plan=/workspace/arc2026/eval_out/vast_qwen38_fp8_nomtp_codeonly_low_promptonly_16k_c8_holdout15_plan_20260828.json
experiment=fp8_nomtp_codeonly_low_promptonly_16k_holdout15
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

[[ ! -e "$archive_dir" ]] || {
  echo "archive target already exists: $archive_dir" >&2
  exit 1
}

ssh -i "$key" -p "$port" -o BatchMode=yes "$host" python3 - \
  "$remote_root/orchestrator.state.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in (state.get("jobs") or {}).values()]
if len(statuses) != 15 or any(status != "complete" for status in statuses):
    raise SystemExit(f"run is not naturally terminal: {statuses}")
if state.get("failed_count") != 0:
    raise SystemExit(f"orchestrator failures: {state.get('failed_count')}")
print("verified naturally terminal 15/15, zero orchestrator failures")
PY

stage=${ARC_ARCHIVE_STAGE:-}
if [[ -z "$stage" ]]; then
  stage=$(mktemp -d "$archive_parent/.${archive_name}.staging.XXXXXX")
else
  [[ -d "$stage" ]] || {
    echo "resume staging directory does not exist: $stage" >&2
    exit 1
  }
fi
run_dir=$stage/$(basename "$remote_root")
mkdir -p "$run_dir" "$stage/provenance"
rsync -a --protect-args -e "ssh -i $key -p $port -o BatchMode=yes" \
  "$host:$remote_root/" "$run_dir/"
scp -q -i "$key" -P "$port" "$host:$remote_plan" "$stage/provenance/"
for source in \
  /workspace/arc2026/src/modules/arc_tools.py \
  /workspace/arc2026/scripts/run_nvarc_opencode_fallback.py \
  /workspace/arc2026/scripts/orchestrate_opencode_experiment_queue.py; do
  scp -q -i "$key" -P "$port" "$host:$source" "$stage/provenance/"
done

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
  --runtime-tool "$stage/provenance/arc_tools.py" \
  --output "$stage/independent_protocol_audit.json" >/dev/null

python3 - "$stage/independent_score.json" "$stage/independent_protocol_audit.json" "$stage/AUDIT.md" <<'PY'
import json, pathlib, sys
score_path, audit_path, output_path = sys.argv[1:]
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
text = f"""# Independently audited Vast FP8 code-only quality arm

- Host: Vast contract 49013012 (`root@185.101.222.16:17358`)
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
  printf 'remote_host  %s:%s\n' "$host" "$port"
  printf 'remote_root  %s\n' "$remote_root"
} >"$stage/PROVENANCE.txt"
(
  cd "$stage"
  sums_tmp=$(mktemp /tmp/arc-vast-codeonly-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
chmod -R a-w "$stage"
mv "$stage" "$archive_dir"
echo "immutable audited archive: $archive_dir"
