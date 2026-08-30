#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_pre24k_cap1800_confirm15_c8_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_pre24k_cap1800_confirm15_c8_gh200a_20260830
dashboard_base=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-pre24k-cap1800-confirm15-20260830
plan=$repo/docs/experiments/qwen38_pre24k_cap1800_confirm15_gh200a_plan_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
settings=$repo/eval_out/qwen38_pre24k_cap1800_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
dashboard_unit=arc-dashboard-gh200a-qwen38-pre24k-cap1800-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$settings" ]]

say 'waiting for capped pre24K confirm15 generation'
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

work=$(mktemp -d /tmp/qwen38-pre24k-cap1800-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$settings" \
  scripts/launch_gh200a_qwen38_pre24k_cap1800_confirm15_20260830.sh \
  scripts/finalize_gh200a_qwen38_pre24k_cap1800_confirm15_20260830.sh \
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
  "$work/comparison.json" <<'PY'
import json
from pathlib import Path
import sys

score = json.load(open(sys.argv[1]))
sandbox = json.load(open(sys.argv[2]))
static = json.load(open(sys.argv[3]))
sandbox_rc = int(sys.argv[4])
static_rc = int(sys.argv[5])
out = Path(sys.argv[6])
required = {
    "task_count": 15,
    "query_count": 25,
    "protocol_clean_tasks": 15,
    "successful_forbidden_executions": 0,
}
for key, value in required.items():
    if score.get(key) != value:
        raise SystemExit(f"terminal score mismatch {key}: {score.get(key)} != {value}")
if sandbox_rc or static_rc or not sandbox.get("clean") or not static.get("clean"):
    raise SystemExit("sandbox/static audit failed")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("successful forbidden execution")
old_wall = 23402.146
new_wall = float(score["orchestrator_wall_seconds"])
comparison = {
    "protocol": "qwen38-pre24k-cap1800-confirm15-runtime-comparison-v1",
    "status": "audited_generation_source; W512 hybrid gate pending",
    "capped_confirm15": {
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "fully_solved_tasks_top1": score["fully_solved_tasks_top1"],
        "query_top1": score["query_top1"],
        "wall_seconds": new_wall,
        "points_per_hour": score["official_top2_points"] * 3600 / new_wall,
    },
    "uncapped_full30_reference": {
        "official_top2_points": 13.833333333333334,
        "fully_solved_tasks_top2": 12,
        "wall_seconds": old_wall,
    },
    "runtime": {
        "new_wall_vs_uncapped_full30_ratio": new_wall / old_wall,
        "hard_wall_gate": new_wall <= 4200,
    },
    "w512_hybrid_gate_pending": True,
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
touch "$work/AUDIT_COMPLETE"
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
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable capped pre24K archive complete: $archive"
