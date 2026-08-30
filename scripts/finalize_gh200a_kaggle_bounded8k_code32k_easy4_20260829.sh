#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
unit=arc-gh200a-kaggle-bounded8k-code32k-easy4-c4-20260829.service
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_kaggle_bounded8k_code32k_easy4_c4_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_kaggle_bounded8k_code32k_easy4_c4_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-kaggle-bounded8k-code32k-easy4-20260829
dashboard_unit=arc-dashboard-gh200a-kaggle-bounded8k-code32k-easy4-20260829.service
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$archive" ]]
say 'waiting for bounded8k/code32k easy4 terminal state'
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "pid=\$(cat '$remote_root/evaluator.pid' 2>/dev/null || true); [[ \$pid =~ ^[0-9]+$ ]] && kill -0 \$pid 2>/dev/null"; do
  sleep 20
done
if ! ssh "$host" "test -s '$remote_root/records.json'"; then
  say 'evaluator exited without records.json'
  exit 1
fi
ssh "$host" "test -s '$remote_root/records.json' && cp '$remote_root/records.json' '$remote_root/final.records.json' && touch '$remote_root/COMPLETE'"
while [[ ! -s "$dashboard.json" ]] || ! python3 - "$dashboard.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
summary = data.get("summary") or {}
raise SystemExit(0 if summary.get("run_final") else 1)
PY
do
  sleep 10
done
systemctl --user stop "$dashboard_unit"

mkdir "$archive" "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
cp --reflink=auto "$dashboard.json" "$dashboard.html" \
  eval_out/gh200a_kaggle_bounded8k_code32k_easy4_challenges_20260829.json \
  eval_out/gh200a_kaggle_bounded8k_code32k_easy4_solutions_20260829.json \
  scripts/launch_gh200a_kaggle_bounded8k_code32k_easy4_20260829.sh \
  "$archive/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$archive/run/final.records.json" \
  --solutions "$solutions" \
  --output "$archive/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$archive/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$archive/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$archive/sandbox_audit.json"

.venv/bin/python - "$archive/independent_score.json" "$archive/sandbox_audit.json" <<'PY'
import json, sys
score = json.load(open(sys.argv[1])); audit = json.load(open(sys.argv[2]))
for key, value in {"task_count": 4, "query_count": 4, "protocol_clean_tasks": 4, "successful_forbidden_executions": 0}.items():
    if score.get(key) != value:
        raise SystemExit(f"easy4 structural audit failed {key}: {score.get(key)} != {value}")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("easy4 sandbox audit found successful forbidden access")
if (audit.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("easy4 workspace audit found an issue")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("easy4 runtime tool audit is not clean")
print(
    f"easy4 terminal audit passed: official={score['official_top2_points']}/4 "
    f"strict={score['strict_top2_points']}/4 exact={score['fully_solved_tasks_top2']} "
    f"errors={score['error_queries']}"
)
PY

find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
sha256sum -c "$archive/SHA256SUMS" >/dev/null
touch "$archive/AUDIT_COMPLETE"
say "immutable bounded8k/code32k easy4 archive complete: $archive"
