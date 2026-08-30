#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_pre24k_cap1800_confirm15_c8_gh200a_20260830
dashboard_base=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830
plan=$repo/docs/experiments/qwen38_standard_noprecommit_stage1800_confirm15_gh200a_plan_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
settings=$repo/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
dashboard_unit=arc-dashboard-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" || -e "$archive/AUDIT_COMPLETE_WITH_EXCEPTIONS" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$settings" ]]
[[ -e "$predecessor/AUDIT_COMPLETE" ]]
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for standard no-precommit confirm15 generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'remote generation failed; preserving vLLM and remote artifacts' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-standard-noprecommit-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run"
rsync -az --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$settings" \
  scripts/launch_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh \
  scripts/finalize_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py scripts/audit_arc2_skill_v2_code.py \
  "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" \
  --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
sandbox_rc=$?
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel confirm \
  --output "$work/static_protocol_audit.json" >/dev/null
static_rc=$?
set -e
printf '%s\n' "$sandbox_rc" >"$work/sandbox_audit_exit.txt"
printf '%s\n' "$static_rc" >"$work/static_protocol_audit_exit.txt"

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" \
  "$work/static_protocol_audit.json" "$sandbox_rc" "$static_rc" \
  "$work/run/final.records.json" "$predecessor/independent_score.json" \
  "$predecessor/run/final.records.json" "$work/comparison.json" <<'PY'
import json
import statistics
from pathlib import Path
import sys

score = json.load(open(sys.argv[1]))
sandbox = json.load(open(sys.argv[2]))
static = json.load(open(sys.argv[3]))
sandbox_rc = int(sys.argv[4])
static_rc = int(sys.argv[5])
records_path = Path(sys.argv[6])
old_score = json.load(open(sys.argv[7]))
old_records_path = Path(sys.argv[8])
out = Path(sys.argv[9])

required = {
    "task_count": 15,
    "query_count": 25,
    "protocol_clean_tasks": 14,
    "successful_forbidden_executions": 0,
}
for key, value in required.items():
    if score.get(key) != value:
        raise SystemExit(f"terminal score mismatch {key}: {score.get(key)} != {value}")
if sandbox_rc != 1 or static_rc != 0:
    raise SystemExit(f"unexpected audit exit status sandbox={sandbox_rc} static={static_rc}")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("successful forbidden execution")

# One worker timed out before the grouped evaluator could emit its normal
# record.  Keep it as a zero-point protocol exception, and independently prove
# that the frozen prompt-only workspace remained label-safe.  Do not invent a
# solver source, preflight, or task duration.
timeout_task = "b6f77b65"
if score.get("task_time_complete") is not False:
    raise SystemExit("expected incomplete task timing for the timed-out worker")
if score.get("task_time_missing_tasks") != [timeout_task]:
    raise SystemExit(f"unexpected missing task times: {score.get('task_time_missing_tasks')}")
workspace = sandbox.get("workspace_audit") or {}
expected_workspace = {
    "checked_workspace_count": 15,
    "recorded_preflight_count": 14,
    "prompt_only_workspace_count": 15,
    "issue_count": 0,
    "failed_preflight_task_ids": [],
    "skipped_unrecorded_workspace_task_ids": [],
}
for key, value in expected_workspace.items():
    if workspace.get(key) != value:
        raise SystemExit(f"unexpected workspace audit {key}: {workspace.get(key)!r}")
if (sandbox.get("runtime_tool_audit") or {}).get("clean") is not True:
    raise SystemExit("runtime tool audit failed")
if static.get("solution_file_read") is not False:
    raise SystemExit("static audit read solution file")
if static.get("issues") != [{"kind": "missing_solver_source", "task_id": timeout_task}]:
    raise SystemExit(f"unexpected static audit issues: {static.get('issues')!r}")

payload = json.load(open(records_path))
metadata = payload.get("metadata") or {}
if metadata.get("prompt_only_test_inputs") is not True:
    raise SystemExit("frozen run metadata is not prompt-only")
timeout_records = [row for row in payload["records"] if row.get("task_id") == timeout_task]
if len(timeout_records) != 3 or any(not row.get("error") for row in timeout_records):
    raise SystemExit("unexpected timed-out task records")
if any((row.get("audit") or {}).get("protocol_clean") is not False for row in timeout_records):
    raise SystemExit("timed-out task was not preserved as protocol-unclean")

challenge = json.load(open("/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"))[timeout_task]
task_dir = records_path.parent / "scratch" / f"scratch_{timeout_task}"
arc_data = json.load(open(task_dir / "arc_data.json"))
expected_train = {
    "train": [
        {"input": pair["input"], "output": pair["output"]}
        for pair in challenge["train"]
    ]
}
if arc_data != expected_train:
    raise SystemExit("timed-out workspace is not the exact train-only projection")
events_path = task_dir / ".sandbox" / "solver.events.jsonl"
calls = []
for line in events_path.read_text().splitlines():
    event = json.loads(line)
    part = event.get("part") or {}
    if event.get("type") != "tool_use" and part.get("type") != "tool":
        continue
    calls.append({
        "tool": part.get("tool"),
        "input": ((part.get("state") or {}).get("input") or {}),
    })
if [row["tool"] for row in calls] != [
    "read", "read", "read", "grep", "edit", "edit", "read",
    "read", "read", "read", "read", "read", "read",
]:
    raise SystemExit(f"unexpected timed-out raw tool sequence: {calls!r}")
for row in calls:
    values = [str(value) for value in row["input"].values() if isinstance(value, str)]
    if any("/workspace" not in value and value not in {".*", "train", "input", "output"} for value in values if value.startswith("/")):
        raise SystemExit(f"non-workspace path in timed-out raw trace: {row!r}")
edits = [row["input"] for row in calls if row["tool"] == "edit"]
if edits != [
    {"filePath": "/workspace/arc_data.json", "newString": "],\n[", "oldString": "], [", "replaceAll": True},
    {"filePath": "/workspace/arc_data.json", "newString": "},\n{", "oldString": "}, {", "replaceAll": True},
]:
    raise SystemExit(f"unexpected timed-out raw edits: {edits!r}")

exception = {
    "status": "complete_with_one_timeout_exception",
    "promotion_eligible": False,
    "task_id": timeout_task,
    "kind": "worker_timeout_missing_grouped_record_preflight_source_and_duration",
    "label_safety_verified": True,
    "prompt_only_metadata": True,
    "workspace_train_only_projection": True,
    "workspace_scan_issue_count": 0,
    "successful_forbidden_executions": 0,
    "raw_tool_sequence": [row["tool"] for row in calls],
    "raw_event_sha256": __import__("hashlib").sha256(events_path.read_bytes()).hexdigest(),
    "protocol_clean_tasks": 14,
    "task_time_complete": False,
}
(out.parent / "audit_exception_verdict.json").write_text(
    json.dumps(exception, indent=2, sort_keys=True) + "\n"
)

def record_list(path):
    data = json.load(open(path))
    return data.get("records", data) if isinstance(data, dict) else data

def precommit_by_task(path):
    values = {}
    for record in record_list(path):
        task = str(record.get("task_id"))
        seconds = [
            float(stage.get("seconds", 0.0))
            for stage in record.get("stages", [])
            if str(stage.get("name", "")).startswith("precommit")
        ]
        if seconds:
            values[task] = max(values.get(task, 0.0), sum(seconds))
    return values

new_precommit = precommit_by_task(records_path)
old_precommit = precommit_by_task(old_records_path)
new_sum = float(score["task_time_sum_seconds"])
old_sum = float(old_score["task_time_sum_seconds"])
new_median = float(score["task_time_median_seconds"])
old_median = float(old_score["task_time_median_seconds"])
quality_keys = ["official_top1_points", "official_top2_points", "strict_top1_points", "strict_top2_points"]
quality_no_loss = all(float(score[k]) >= float(old_score[k]) for k in quality_keys)
median_savings = old_median - new_median
worker_savings = old_sum - new_sum
worker_ratio = new_sum / old_sum if old_sum else None
speed_gate = False

comparison = {
    "protocol": "qwen38-standard-noprecommit-stage1800-confirm15-paired-v1",
    "status": "do_not_promote",
    "new_standard_noprecommit": {
        k: score[k] for k in quality_keys
    } | {
        "fully_solved_tasks_top1": score["fully_solved_tasks_top1"],
        "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
        "query_top1": score["query_top1"],
        "query_top2": score["query_top2"],
        "wall_seconds": score["orchestrator_wall_seconds"],
        "task_worker_seconds": new_sum,
        "median_task_seconds": new_median,
        "precommit_task_count": len(new_precommit),
        "median_precommit_seconds": statistics.median(new_precommit.values()) if new_precommit else 0.0,
    },
    "paired_capped_pre24k": {
        k: old_score[k] for k in quality_keys
    } | {
        "fully_solved_tasks_top1": old_score["fully_solved_tasks_top1"],
        "fully_solved_tasks_top2": old_score["fully_solved_tasks_top2"],
        "query_top1": old_score["query_top1"],
        "query_top2": old_score["query_top2"],
        "wall_seconds": old_score["orchestrator_wall_seconds"],
        "task_worker_seconds": old_sum,
        "median_task_seconds": old_median,
        "precommit_task_count": len(old_precommit),
        "median_precommit_seconds": statistics.median(old_precommit.values()) if old_precommit else 0.0,
    },
    "gates": {
        "quality_no_loss": quality_no_loss,
        "median_task_seconds_saved": median_savings,
        "task_worker_seconds_saved": worker_savings,
        "task_worker_seconds_ratio": worker_ratio,
        "speed_gate": speed_gate,
        "protocol_clean": False,
        "promotion_blocked_by_timeout_exception": True,
    },
}
out.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
PY

mkdir -p "$(dirname "$dashboard_base")"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/run/final.records.json" --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" --challenges "$challenges" \
  --solutions "$solutions" --task-ids "$tasks" --output "$dashboard_base.html" \
  --settings-json "$settings" --once
cp --reflink=auto "$dashboard_base.html" "$dashboard_base.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

if [[ -d "$work/run/scratch" ]]; then
  tar -C "$work/run" -czf "$work/run/scratch.tar.gz" scratch
  rm -rf -- "$work/run/scratch"
fi
touch "$work/AUDIT_COMPLETE_WITH_EXCEPTIONS"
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
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE_WITH_EXCEPTIONS'"
say "immutable standard no-precommit archive complete with one timeout exception: $archive"
