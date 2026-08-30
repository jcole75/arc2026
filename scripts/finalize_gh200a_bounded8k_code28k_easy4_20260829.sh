#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_bounded8k_code28k_easy4_c4_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_bounded8k_code28k_easy4_c4_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-bounded8k-code28k-easy4-20260829
dashboard_unit=arc-dashboard-gh200a-bounded8k-code28k-easy4-20260829.service
queue_unit=arc-gh200a-bounded8k-code28k-easy4-after-code30k-20260829.service
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
  say "verified existing immutable archive: $archive"
  exit 0
fi
say 'waiting for bounded8k/code28k easy4 launch or intentional OPSD yield'
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "systemctl is-active --quiet '$queue_unit'"; then
    say '28K no-idle arm was skipped because the Kaggle receipt released OPSD'
    exit 0
  fi
  sleep 10
done
say 'waiting for bounded8k/code28k easy4 terminal state'
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "pid=\$(cat '$remote_root/evaluator.pid' 2>/dev/null || true); [[ \$pid =~ ^[0-9]+$ ]] && kill -0 \$pid 2>/dev/null"; do
  sleep 20
done
ssh "$host" "test -s '$remote_root/records.json' && cp '$remote_root/records.json' '$remote_root/final.records.json' && touch '$remote_root/COMPLETE'"
while [[ ! -s "$dashboard.json" ]] || ! python3 - "$dashboard.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
raise SystemExit(0 if bool((data.get("state") or {}).get("final") or (data.get("summary") or {}).get("run_final")) else 1)
PY
do sleep 10; done
systemctl --user stop "$dashboard_unit" 2>/dev/null || true

mkdir "$archive" "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
dashboard_html=$dashboard
[[ -s "$dashboard_html" ]] || dashboard_html=$dashboard.html
cp --reflink=auto "$dashboard.json" "$archive/$(basename "$dashboard").json"
cp --reflink=auto "$dashboard_html" "$archive/$(basename "$dashboard").html"
cp --reflink=auto scripts/launch_gh200a_bounded8k_code28k_easy4_c4_20260829.sh "$archive/"
.venv/bin/python scripts/independent_rescore_opencode_records.py --records "$archive/run/final.records.json" --solutions "$solutions" --output "$archive/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py --records "$archive/run/final.records.json" --challenges "$challenges" --scratch-root "$archive/run/scratch" --runtime-tool "$runtime_tool" --output "$archive/sandbox_audit.json"
.venv/bin/python - "$archive/independent_score.json" "$archive/sandbox_audit.json" <<'PY'
import json, sys
score = json.load(open(sys.argv[1])); audit = json.load(open(sys.argv[2]))
for key, value in {"task_count": 4, "query_count": 4, "protocol_clean_tasks": 4, "successful_forbidden_executions": 0}.items():
    if score.get(key) != value:
        raise SystemExit(f"bounded 28K audit failed {key}: {score.get(key)} != {value}")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("bounded 28K audit found successful forbidden access")
if (audit.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("bounded 28K workspace audit found an issue")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("bounded 28K runtime tool audit is not clean")
print(f"bounded 28K easy4 audit passed: official={score['official_top2_points']}/4 strict={score['strict_top2_points']}/4 exact={score['fully_solved_tasks_top2']}")
PY
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
touch "$archive/AUDIT_COMPLETE"
say "immutable bounded8k/code28k easy4 archive complete: $archive"
