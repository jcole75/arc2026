#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c4_holdout15_gh200b_20260829
arm=coverage1h_pre32k_promptonly_stop_xhigh_c4_holdout15
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c4_holdout15_gh200b_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-coverage1h-pre32k-xhigh-c4-holdout15-20260829
dashboard_unit=arc-dashboard-gh200b-coverage1h-pre32k-xhigh-c4-holdout15-20260829.service
plan=$repo/docs/experiments/gh200b_coverage1h_pre32k_xhigh_c4_holdout15_plan_20260829.json
settings=$repo/docs/experiments/gh200b_coverage1h_pre32k_xhigh_c4_holdout15_dashboard_settings_20260829.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$archive" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == a7494de07f0333d8ad26aa9473ebe42d6f5cd13fbe36b8a3806903356f04d570 ]]
[[ "$(sha256sum "$settings" | awk '{print $1}')" == ef4cfdb3efce78b27d39daff8869e7a99b2844844c4f23f46e5aed1388cba41d ]]
[[ "$(sha256sum "$runtime_tool" | awk '{print $1}')" == 59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3 ]]

say "waiting for terminal GH200B c4/pre32K state"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "python3 - '$remote_root/orchestrator.state.json'" <<'PY'
import json, sys
try:
    state = json.load(open(sys.argv[1]))
except (FileNotFoundError, json.JSONDecodeError):
    raise SystemExit(1)
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
raise SystemExit(0 if len(statuses) == 15 and all(x == "complete" for x in statuses) else 1)
PY
do
  sleep 30
done

say "waiting for the exact dashboard to become terminal"
while [[ ! -s "$dashboard.json" ]] || ! python3 - "$dashboard.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
raise SystemExit(0 if (data.get("state") or {}).get("final") else 1)
PY
do
  sleep 10
done
systemctl --user stop "$dashboard_unit"

mkdir "$archive"
mkdir "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
cp --reflink=auto "$dashboard.json" "$dashboard.html" "$plan" "$settings" "$archive/"

records=$archive/run/$arm/aggregate.records.json
state=$archive/run/orchestrator.state.json
scratch=$archive/run/$arm
.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$records" \
  --solutions "$solutions" \
  --orchestrator-state "$state" \
  --output "$archive/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$records" \
  --challenges "$challenges" \
  --scratch-root "$scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$archive/sandbox_audit.json"

.venv/bin/python - "$archive/independent_score.json" "$archive/sandbox_audit.json" <<'PY'
import json, sys
score = json.load(open(sys.argv[1]))
audit = json.load(open(sys.argv[2]))
expected = {
    "task_count": 15,
    "query_count": 25,
    "protocol_clean_tasks": 15,
    "successful_forbidden_executions": 0,
}
for key, value in expected.items():
    if score.get(key) != value:
        raise SystemExit(f"terminal c4 audit failed {key}: {score.get(key)} != {value}")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("terminal c4 sandbox audit found successful forbidden access")
if (audit.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("terminal c4 workspace audit found an issue")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("terminal c4 runtime tool audit is not clean")
print(
    "c4/pre32K terminal audit passed: "
    f"official={score['official_top2_points']}/15 "
    f"strict={score['strict_top2_points']}/15 "
    f"exact={score['fully_solved_tasks_top2']}"
)
PY

find "$archive" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
say "immutable GH200B c4/pre32K archive complete: $archive"
