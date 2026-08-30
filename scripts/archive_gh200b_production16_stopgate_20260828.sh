#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
host=192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_production_xhigh_promptonly_stop_ctx16k_c8_second15_gh200b_20260828
experiment=production_xhigh_promptonly_stop_ctx16k_second15
archive_parent=/media/jcole75/8T/arc2026-runs
archive_name=gh200b-production-xhigh-promptonly-stop-ctx16k-c8-second15-stopgate-20260828
archive_dir=$archive_parent/$archive_name
gate_evidence=/tmp/arc-stopgate-16k-second15-20260828
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

[[ ! -e "$archive_dir" ]]
[[ -s "$gate_evidence/current3_score.json" ]]
[[ -s "$gate_evidence/reference3_score.json" ]]
[[ -s "$gate_evidence/reference_all_score.json" ]]

ssh -o BatchMode=yes "ubuntu@$host" \
  'test "$(sudo systemctl is-active arc-gh200b-production-xhigh-promptonly-stop-ctx16k-c8-second15-20260828.service || true)" = inactive'

stage=$(mktemp -d "$archive_parent/.${archive_name}.staging.XXXXXX")
run_dir=$stage/$(basename "$remote_root")
mkdir -p "$run_dir" "$stage/provenance" "$stage/stop_gate_evidence"
rsync -a --protect-args "ubuntu@$host:$remote_root/" "$run_dir/"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/src/modules/arc_tools.py" \
  "$stage/provenance/arc_tools.runtime.py"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/scripts/run_nvarc_opencode_fallback.py" \
  "$stage/provenance/run_nvarc_opencode_fallback.py"
scp -q "ubuntu@$host:/home/ubuntu/arc2026/scripts/orchestrate_opencode_experiment_queue.py" \
  "$stage/provenance/orchestrate_opencode_experiment_queue.py"
cp "$repo/scripts/audit_opencode_sandbox_run.py" \
  "$stage/provenance/audit_opencode_sandbox_run.py"
cp "$repo/scripts/independent_rescore_opencode_records.py" \
  "$stage/provenance/independent_rescore_opencode_records.py"
cp "$gate_evidence/current3_score.json" "$stage/stop_gate_evidence/current_matched8_score.json"
cp "$gate_evidence/reference3_score.json" "$stage/stop_gate_evidence/reference_matched8_score.json"
cp "$gate_evidence/reference_all_score.json" "$stage/stop_gate_evidence/reference_full30_score.json"

records=$run_dir/$experiment/aggregate.records.json
state=$run_dir/orchestrator.state.json
python3 "$stage/provenance/independent_rescore_opencode_records.py" \
  --records "$records" \
  --solutions "$solutions" \
  --orchestrator-state "$state" \
  --output "$stage/independent_score.json"
python3 "$stage/provenance/audit_opencode_sandbox_run.py" \
  --records "$records" \
  --challenges "$challenges" \
  --scratch-root "$run_dir/$experiment" \
  --runtime-tool "$stage/provenance/arc_tools.runtime.py" \
  --output "$stage/independent_protocol_audit.json" >/dev/null

python3 - "$stage" "$records" <<'PY'
import json, pathlib, sys
stage = pathlib.Path(sys.argv[1])
score = json.loads((stage / "independent_score.json").read_text())
audit = json.loads((stage / "independent_protocol_audit.json").read_text())
records_payload = json.loads(pathlib.Path(sys.argv[2]).read_text())
records = records_payload["records"]
current = json.loads((stage / "stop_gate_evidence/current_matched8_score.json").read_text())
reference = json.loads((stage / "stop_gate_evidence/reference_matched8_score.json").read_text())
reference_all = json.loads((stage / "stop_gate_evidence/reference_full30_score.json").read_text())
ease = (
    (reference["official_top1_points"] / reference["task_count"])
    / (reference_all["official_top1_points"] / reference_all["task_count"])
)
top1_ratio = current["official_top1_points"] / reference["official_top1_points"]
top2_ratio = current["official_top2_points"] / reference["official_top2_points"]
gate = {
    "format_version": 1,
    "matched_tasks": current["task_count"],
    "actual_top1_points": current["official_top1_points"],
    "actual_top2_points": current["official_top2_points"],
    "reference_top1_points": reference["official_top1_points"],
    "reference_top2_points": reference["official_top2_points"],
    "top1_ratio": top1_ratio,
    "top2_ratio": top2_ratio,
    "historical_ease_ratio": ease,
    "gate_triggered": bool(
        current["task_count"] >= 8
        and reference["official_top1_points"] >= 2
        and ease >= 0.8
        and top1_ratio < 0.5
        and top2_ratio < 0.5
    ),
}
if not gate["gate_triggered"]:
    raise SystemExit(f"stop gate was not proven: {gate}")
if score.get("successful_forbidden_executions") != 0:
    raise SystemExit("stopped run had successful forbidden execution")
if audit["tool_trace_audit"]["successful_forbidden_count"] != 0:
    raise SystemExit("stopped run had successful forbidden tool access")
if audit["runtime_tool_audit"]["clean"] is not True:
    raise SystemExit("stopped run runtime tool audit failed")
failed_closed = {
    str(row["task_id"])
    for row in records
    if row.get("attempt_1") is None
    and row.get("attempt_2") is None
    and row.get("error")
    and not (row.get("audit") or {}).get("protocol_clean", False)
}
workspace_issues = audit["workspace_audit"]["issues"]
unverified = {
    str(row.get("task_id"))
    for row in workspace_issues
    if row.get("kind") == "arc_data_not_label_free_projection"
}
if any(row.get("kind") != "arc_data_not_label_free_projection" for row in workspace_issues):
    raise SystemExit(f"unexpected stopped-run workspace issue: {workspace_issues}")
if unverified - failed_closed:
    raise SystemExit(f"usable task workspace was not label-safe: {unverified - failed_closed}")
(stage / "PROTOCOL_SCOPE.json").write_text(json.dumps({
    "clean_recorded_workspaces": audit["workspace_audit"]["checked_workspace_count"] - len(unverified),
    "failed_closed_unverified_task_ids": sorted(unverified),
    "skipped_pending_workspace_task_ids": audit["workspace_audit"].get(
        "skipped_unrecorded_workspace_task_ids", []
    ),
    "successful_forbidden_accesses": 0,
    "quality_contribution_from_unverified_tasks": 0.0,
}, indent=2, sort_keys=True) + "\n")
(stage / "STOP_GATE.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
(stage / "AUDIT.md").write_text(
    "# GH200B production16 second15 stop-gate archive\n\n"
    f"- Final archived coverage: {score['task_count']} tasks / {score['query_count']} queries\n"
    f"- Official top-1/top-2 points: {score['official_top1_points']}/{score['official_top2_points']}\n"
    f"- Strict top-1/top-2 points: {score['strict_top1_points']}/{score['strict_top2_points']}\n"
    f"- Error queries: {score['error_queries']}\n"
    f"- Stop gate matched tasks: {gate['matched_tasks']}\n"
    f"- Matched actual/reference: {gate['actual_top2_points']}/{gate['reference_top2_points']}\n"
    f"- Historical ease ratio: {gate['historical_ease_ratio']:.6f}\n"
    f"- Clean recorded workspaces: {audit['workspace_audit']['checked_workspace_count'] - len(unverified)}\n"
    f"- Failed-closed workspaces without full traces: {','.join(sorted(unverified)) or 'none'}\n"
    "- Successful forbidden accesses: zero\n"
    "- Protocol conclusion: clean scored outputs; failed-closed unverified tasks contributed zero points.\n"
    "- vLLM was preserved and the strict 30K successor was launched separately.\n"
)
PY

{
  sha256sum "$challenges" "$solutions"
  printf 'remote_host  ubuntu@%s\n' "$host"
  printf 'remote_root  %s\n' "$remote_root"
} >"$stage/PROVENANCE.txt"
(
  cd "$stage"
  sums_tmp=$(mktemp /tmp/arc-stopgate-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
chmod -R a-w "$stage"
mv "$stage" "$archive_dir"
echo "[$(date -Is)] immutable stop-gate archive: $archive_dir"
