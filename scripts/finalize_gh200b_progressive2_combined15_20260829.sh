#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
first=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c8_first8_gh200b_retry_20260829
second=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c7_remaining7_gh200b_20260829
out=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_combined15_gh200b_20260829
records=$out/progressive2_pre32k_xhigh_combined15.records.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

while [[ ! -s "$first/SHA256SUMS" || ! -s "$first/independent_score.json" || ! -s "$first/sandbox_audit.json" || \
         ! -s "$second/SHA256SUMS" || ! -s "$second/independent_score.json" || ! -s "$second/sandbox_audit.json" ]]; do
  sleep 30
done
(cd "$first" && sha256sum -c SHA256SUMS >/dev/null)
(cd "$second" && sha256sum -c SHA256SUMS >/dev/null)
[[ ! -e "$out" ]]
mkdir "$out"

python3 - "$first" "$second" "$records" "$out/combined_audit.json" <<'PY'
import json, pathlib, sys, time
first, second, output, audit_output = map(pathlib.Path, sys.argv[1:])
paths = [
    first / "run/progressive2_pre32k_xhigh_c8_first8.final.records.json",
    second / "run/progressive2_pre32k_xhigh_c7_remaining7.final.records.json",
]
payloads = [json.load(open(path)) for path in paths]
rows = [row for payload in payloads for row in payload["records"]]
task_ids = {row["task_id"] for row in rows}
expected = {"221dfab4","2d0172a1","332f06d7","446ef5d2","53fb4810","581f7754","7666fa5d","78332cb0","7b0280bc","88bcf3b4","8f215267","9bbf930d","b6f77b65","dd6b8c4b","e12f9a14"}
if task_ids != expected or len(rows) != 25:
    raise SystemExit(f"combined record manifest mismatch tasks={len(task_ids)} rows={len(rows)}")
keys = [(row["task_id"], int(row["test_index"])) for row in rows]
if len(keys) != len(set(keys)):
    raise SystemExit("combined records contain duplicate task/query keys")
elapsed = sum(float((payload.get("metadata") or {}).get("elapsed_seconds", 0)) for payload in payloads)
combined = {
    "format_version": 1,
    "protocol": "progressive2-disjoint-first8-plus-remaining7-v1",
    "metadata": {
        "planned_task_count": 15,
        "planned_query_count": 25,
        "elapsed_seconds": elapsed,
        "source_records": [str(path) for path in paths],
        "strict_label_safe": True,
        "task_partition_disjoint": True,
    },
    "records": rows,
}
output.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
source_audits = [json.load(open(first / "sandbox_audit.json")), json.load(open(second / "sandbox_audit.json"))]
source_scores = [json.load(open(first / "independent_score.json")), json.load(open(second / "independent_score.json"))]
checks = {
    "task_partition_disjoint": True,
    "task_count": len(task_ids),
    "query_count": len(rows),
    "source_runtime_tools_clean": all((a.get("runtime_tool_audit") or {}).get("clean") for a in source_audits),
    "source_workspace_issue_count": sum((a.get("workspace_audit") or {}).get("issue_count", 0) for a in source_audits),
    "source_successful_forbidden_count": sum((a.get("tool_trace_audit") or {}).get("successful_forbidden_count", 0) for a in source_audits),
    "source_protocol_clean_tasks": sum(int(s.get("protocol_clean_tasks", 0)) for s in source_scores),
    "generated_unix": time.time(),
}
if checks["source_runtime_tools_clean"] is not True or checks["source_workspace_issue_count"] != 0 or checks["source_successful_forbidden_count"] != 0 or checks["source_protocol_clean_tasks"] != 15:
    raise SystemExit(f"combined source audit failed: {checks}")
audit_output.write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
PY

cd "$repo"
.venv/bin/python scripts/independent_rescore_opencode_records.py --records "$records" --solutions "$solutions" --output "$out/independent_score.json"
python3 - "$out/independent_score.json" <<'PY'
import json, sys
s=json.load(open(sys.argv[1]))
for key,value in {"task_count":15,"query_count":25,"protocol_clean_tasks":15,"successful_forbidden_executions":0}.items():
    if s.get(key) != value: raise SystemExit(f"combined score failed {key}: {s.get(key)} != {value}")
print(f"combined15 official={s['official_top2_points']}/15 strict={s['strict_top2_points']}/15 exact={s['fully_solved_tasks_top2']}")
PY
cp --reflink=auto "$first/independent_score.json" "$out/first8_independent_score.json"
cp --reflink=auto "$second/independent_score.json" "$out/remaining7_independent_score.json"
find "$out" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$out/SHA256SUMS"
(cd "$out" && sha256sum -c SHA256SUMS >/dev/null)
touch "$out/AUDIT_COMPLETE"
printf '[%s] immutable progressive2 combined15 archive complete: %s\n' "$(date -Is)" "$out"
