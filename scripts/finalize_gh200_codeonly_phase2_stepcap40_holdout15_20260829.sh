#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 HOST ROOT_SLUG DASHBOARD_STEM DASHBOARD_UNIT" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
host=$1
root_slug=$2
dashboard_stem=$3
dashboard_unit=$4
repo=/home/jcole75/arc2026
remote_root=/home/ubuntu/arc2026/eval_out/$root_slug
archive=/media/jcole75/8T/arc2026-runs/$root_slug
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/$dashboard_stem
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py
plan=$repo/docs/experiments/qwen38_codeonly_step_cap40_holdout15_plan_20260829.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
say 'waiting for step-cap40 holdout15 launch'
until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do sleep 10; done
say 'waiting for step-cap40 holdout15 terminal state'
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

if [[ -e "$archive" ]]; then
  [[ -d "$archive/run/scratch" && -s "$archive/run/final.records.json" ]]
  say "resuming structurally complete partial archive: $archive"
else
  mkdir "$archive" "$archive/run"
  rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
fi
dashboard_html=$dashboard
[[ -s "$dashboard_html" ]] || dashboard_html=$dashboard.html
cp --reflink=auto "$dashboard.json" "$archive/$dashboard_stem.json"
cp --reflink=auto "$dashboard_html" "$archive/$dashboard_stem.html"
cp --reflink=auto scripts/launch_gh200_codeonly_phase2_stepcap40_holdout15_20260829.sh "$archive/"
cp --reflink=auto "$plan" "$archive/"
cp --reflink=auto /media/jcole75/8T/arc2026-staging/qwen38-stepcap40-20260829/SHA256SUMS "$archive/BUNDLE_SHA256SUMS"
.venv/bin/python scripts/independent_rescore_opencode_records.py --records "$archive/run/final.records.json" --solutions "$solutions" --output "$archive/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py --records "$archive/run/final.records.json" --challenges "$challenges" --scratch-root "$archive/run/scratch" --runtime-tool "$runtime_tool" --output "$archive/sandbox_audit.json"
.venv/bin/python - "$archive/run/final.records.json" "$archive/independent_score.json" "$archive/sandbox_audit.json" <<'PY'
import json, sys
records = json.load(open(sys.argv[1])); score = json.load(open(sys.argv[2])); audit = json.load(open(sys.argv[3]))
if (records.get("metadata") or {}).get("max_agent_steps") != 40:
    raise SystemExit("step-cap40 audit found the wrong max_agent_steps")
for key, value in {"task_count": 15, "query_count": 25, "protocol_clean_tasks": 15, "successful_forbidden_executions": 0}.items():
    if score.get(key) != value:
        raise SystemExit(f"step-cap40 audit failed {key}: {score.get(key)} != {value}")
if (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("step-cap40 audit found successful forbidden access")
if (audit.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("step-cap40 workspace audit found an issue")
if not (audit.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("step-cap40 runtime tool audit is not clean")
print(f"step-cap40 audit passed: official={score['official_top2_points']}/15 strict={score['strict_top2_points']}/15 exact={score['fully_solved_tasks_top2']}")
PY
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
touch "$archive/AUDIT_COMPLETE"
say "immutable step-cap40 holdout15 archive complete: $archive"
