#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c7_remaining7_gh200b_20260829
remote_final=$remote_root/progressive2_pre32k_xhigh_c7_remaining7.final.records.json
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c7_remaining7_gh200b_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-progressive2-pre32k-xhigh-c7-remaining7-20260829
dashboard_unit=arc-dashboard-gh200b-progressive2-pre32k-xhigh-c7-remaining7-20260829.service
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$archive" ]]
say "waiting for terminal progressive2 remaining7 records"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_final' -a -s '$remote_root/QUEUE_COMPLETE'"; do sleep 30; done
while [[ ! -s "$dashboard.json" ]] || ! python3 - "$dashboard.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
is_final = bool((data.get("state") or {}).get("final") or (data.get("summary") or {}).get("run_final"))
raise SystemExit(0 if is_final else 1)
PY
do sleep 10; done
systemctl --user stop "$dashboard_unit"

mkdir "$archive" "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
cp --reflink=auto "$dashboard.json" "$dashboard.html" \
  eval_out/gh200b_progressive2_remaining7_challenges_20260829.json \
  eval_out/gh200b_progressive2_remaining7_solutions_20260829.json \
  scripts/queue_gh200b_progressive2_remaining7_after_audit_20260829.sh \
  "$archive/"

records=$archive/run/progressive2_pre32k_xhigh_c7_remaining7.final.records.json
.venv/bin/python scripts/independent_rescore_opencode_records.py --records "$records" --solutions "$solutions" --output "$archive/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py --records "$records" --challenges "$challenges" --scratch-root "$archive/run/scratch" --runtime-tool "$runtime_tool" --output "$archive/sandbox_audit.json"

.venv/bin/python - "$archive/independent_score.json" "$archive/sandbox_audit.json" <<'PY'
import json, sys
score = json.load(open(sys.argv[1])); audit = json.load(open(sys.argv[2]))
for key, value in {"task_count": 7, "query_count": 12, "protocol_clean_tasks": 7, "successful_forbidden_executions": 0}.items():
    if score.get(key) != value:
        raise SystemExit(f"remaining7 audit failed {key}: {score.get(key)} != {value}")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("remaining7 sandbox audit found successful forbidden access")
if (audit.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("remaining7 workspace audit found an issue")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("remaining7 runtime tool audit is not clean")
print(f"remaining7 terminal audit passed: official={score['official_top2_points']}/7 strict={score['strict_top2_points']}/7 exact={score['fully_solved_tasks_top2']}")
PY

find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
touch "$archive/AUDIT_COMPLETE"
say "immutable progressive2 remaining7 archive complete: $archive"
