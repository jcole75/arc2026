#!/usr/bin/env bash
set -Eeuo pipefail

# Archive an intentionally partial adaptive-two-pass run after its registered
# matched-reference stop gate.  The stopped jobs are never represented as a
# full holdout score, and the external vLLM process must remain healthy.
repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
service=arc-gh200a-qwen38-adaptive-two-pass-confirm15-v2-20260830.service
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_adaptive_two_pass_confirm15_v2_c8_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_adaptive_two_pass_confirm15_v2_c8_stopgate_gh200a_20260830
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-opencode-adaptive-two-pass-confirm15-v2-20260830.html
plan=$repo/docs/experiments/qwen38_adaptive_two_pass_confirm15_gh200a_plan_v2_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
reference=$repo/docs/experiments/qwen38_confirm15_frozen_primary_reference_dashboard_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE_WITH_EXCEPTIONS" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable stop-gate archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$dashboard" && -s "${dashboard%.html}.json" ]]
[[ -s "$plan" && -s "$panel" && -s "$reference" ]]

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" python3 - \
  "$service" "$remote_root" <<'PY'
import json
import pathlib
import subprocess
import sys

service, root_s = sys.argv[1:]
root = pathlib.Path(root_s)
state = subprocess.check_output(
    ["systemctl", "--user", "show", service, "-p", "ActiveState", "--value"],
    text=True,
).strip()
if state != "inactive":
    raise SystemExit(f"stopped service is not inactive: {state}")
for name in ("STOP_GATE_COMPLETE", "registered_stop_gate.json", "final.records.json", "submission.json"):
    if not (root / name).is_file() or (root / name).stat().st_size == 0:
        raise SystemExit(f"missing stop-gate artifact: {name}")
receipt = json.loads((root / "registered_stop_gate.json").read_text())
if receipt.get("all_conditions_satisfied") is not True:
    raise SystemExit("remote stop-gate receipt is not satisfied")
vllm_pid = int(receipt["vllm_pid"])
stat = pathlib.Path(f"/proc/{vllm_pid}/stat")
if not stat.is_file() or int(stat.read_text().split()[21]) != int(receipt["vllm_starttime"]):
    raise SystemExit("preserved vLLM identity changed")
subprocess.run(
    ["curl", "-fsS", "--max-time", "5", "http://127.0.0.1:8000/health"],
    check=True,
    stdout=subprocess.DEVNULL,
)
PY

work=$(mktemp -d /tmp/qwen38-adaptive-stopgate-finalize.XXXXXX)
archive_stage=
cleanup() {
  if [[ -n "${work:-}" && -d "$work" ]]; then
    rm -rf -- "$work"
  fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then
    rm -rf -- "$archive_stage"
  fi
}
trap cleanup EXIT

mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$reference" "$dashboard" \
  "${dashboard%.html}.json" \
  scripts/launch_gh200a_qwen38_adaptive_two_pass_confirm15_20260830.sh \
  scripts/queue_gh200a_qwen38_adaptive_two_pass_confirm15_v2_20260830.sh \
  scripts/finalize_gh200a_qwen38_adaptive_two_pass_confirm15_stopgate_20260830.sh \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py \
  "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" \
  --solutions "$solutions" \
  --output "$work/independent_score.json"

for layout in first second; do
  set +e
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$work/run/final.records.json" \
    --challenges "$challenges" \
    --scratch-root "$work/run/scratch/adaptive_two_pass/$layout" \
    --runtime-tool "$runtime_tool" \
    --output "$work/sandbox_audit_${layout}_layout.json" >/dev/null
  audit_rc=$?
  set -e
  # A scoped stop leaves seven initialized but unrecorded task workspaces, so
  # the general full-run auditor deliberately returns 1.  The verifier below
  # accepts only that documented condition and rejects every substantive issue.
  [[ "$audit_rc" -eq 1 ]]
done

.venv/bin/python - \
  "$work" "${dashboard%.html}.json" "$plan" "$panel" "$reference" <<'PY'
import hashlib
import json
import math
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
dashboard_path, plan_path, panel_path, reference_path = map(pathlib.Path, sys.argv[2:])
score = json.loads((work / "independent_score.json").read_text())
dashboard = json.loads(dashboard_path.read_text())
receipt = json.loads((work / "run/registered_stop_gate.json").read_text())
records = json.loads((work / "run/final.records.json").read_text())
audits = {
    name: json.loads((work / f"sandbox_audit_{name}_layout.json").read_text())
    for name in ("first", "second")
}

expected_ids = [
    "221dfab4", "2d0172a1", "332f06d7", "446ef5d2", "53fb4810",
    "581f7754", "7666fa5d", "78332cb0", "7b0280bc", "88bcf3b4",
    "8f215267", "9bbf930d", "b6f77b65", "dd6b8c4b", "e12f9a14",
]
completed_ids = list((dashboard.get("metrics") or {}).get("completed_task_ids") or [])
completed_set = set(completed_ids)
unfinished_ids = [task_id for task_id in expected_ids if task_id not in completed_set]
expected_skipped = set(unfinished_ids)

checks = {
    "remote_stop_gate_satisfied": receipt.get("all_conditions_satisfied") is True,
    "dashboard_stop_gate_satisfied": (dashboard.get("expectation") or {}).get("clearly_below_expectations") is True,
    "completed_tasks_exactly_8": score.get("task_count") == 8 and len(completed_set) == 8,
    "completed_queries_exactly_14": score.get("query_count") == 14,
    "score_matches_dashboard": (
        math.isclose(float(score.get("official_top1_points") or 0), 1.0)
        and math.isclose(float(score.get("official_top2_points") or 0), 1.0)
        and math.isclose(float(score.get("strict_top1_points") or 0), 1.0)
        and math.isclose(float(score.get("strict_top2_points") or 0), 1.0)
    ),
    "protocol_clean_completed_tasks": score.get("protocol_clean_tasks") == 8,
    "zero_successful_forbidden_executions": score.get("successful_forbidden_executions") == 0,
    "complete_recorded_task_timing": score.get("task_time_complete") is True,
    "expected_panel_and_reference_hashes_present": all(
        path.is_file() and path.stat().st_size > 0
        for path in (plan_path, panel_path, reference_path)
    ),
}

for layout, audit in audits.items():
    workspace = audit.get("workspace_audit") or {}
    checks[f"{layout}_recorded_scope_clean"] = bool(
        audit.get("clean") is False
        and (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") == 0
        and (audit.get("runtime_tool_audit") or {}).get("clean") is True
        and workspace.get("checked_workspace_count") == 8
        and workspace.get("recorded_preflight_count") == 8
        and workspace.get("prompt_only_workspace_count") == 8
        and workspace.get("issue_count") == 0
        and not workspace.get("failed_preflight_task_ids")
        and set(workspace.get("skipped_unrecorded_workspace_task_ids") or []) == expected_skipped
    )

if not all(checks.values()):
    raise SystemExit(f"partial adaptive stop-gate audit failed: {checks}")

combined_audit = {
    "clean": False,
    "recorded_scope_clean": True,
    "reason_full_run_clean_is_false": "seven initialized task workspaces were intentionally stop-gated before records were committed",
    "completed_task_ids": completed_ids,
    "unfinished_task_ids": unfinished_ids,
    "adaptive_layouts": audits,
}
(work / "sandbox_audit.json").write_text(json.dumps(combined_audit, indent=2, sort_keys=True) + "\n")

wall = float((dashboard.get("state") or {}).get("wall_seconds") or 0.0)
solves = int(score.get("fully_solved_tasks_top2") or 0)
verdict = {
    "status": "complete_with_registered_stop_gate",
    "promotion_eligible": False,
    "partial_score_is_not_a_full_holdout_score": True,
    "checks": checks,
    "scope": {
        "expected_tasks": 15,
        "expected_queries": 25,
        "completed_tasks": score["task_count"],
        "completed_queries": score["query_count"],
        "completed_task_ids": completed_ids,
        "unfinished_task_ids": unfinished_ids,
    },
    "score": score,
    "stop_gate": receipt,
    "wall_seconds_at_stop": wall,
    "official_top2_points_per_hour_at_stop": (score["official_top2_points"] * 3600.0 / wall) if wall else None,
    "fully_solved_tasks_top2_per_hour_at_stop": (solves * 3600.0 / wall) if wall else None,
    "preservation": {"vllm_preserved": True},
    "provenance": {
        "dashboard_sha256": hashlib.sha256(dashboard_path.read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    },
}
(work / "audit_verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
(work / "AUDIT_COMPLETE_WITH_EXCEPTIONS").write_text(
    "registered stop gate; 8/15 tasks and 14/25 queries independently audited; not a full-holdout score\n"
)
print(json.dumps({
    "status": verdict["status"],
    "completed_tasks": score["task_count"],
    "completed_queries": score["query_count"],
    "official_top2_points": score["official_top2_points"],
    "strict_top2_points": score["strict_top2_points"],
    "unfinished_task_ids": unfinished_ids,
}, sort_keys=True))
PY

manifest_tmp=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)

archive_stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$archive_stage/"
(cd "$archive_stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive_stage"
mv "$archive_stage" "$archive"
archive_stage=

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE_WITH_EXCEPTIONS'"
say "immutable adaptive stop-gate archive complete: $archive"
