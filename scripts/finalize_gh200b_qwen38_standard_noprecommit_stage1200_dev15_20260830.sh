#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_standard_noprecommit_stage1200_dev15_c8_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1200_dev15_c8_gh200b_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_pre24k_cap1800_dev15_c8_gh200b_20260830
dashboard_base=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen38-standard-noprecommit-stage1200-dev15-20260830
plan=$repo/docs/experiments/qwen38_standard_noprecommit_stage1200_dev15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
settings=$repo/eval_out/qwen38_standard_noprecommit_stage1200_dev15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
dashboard_unit=arc-dashboard-gh200b-qwen38-standard-noprecommit-stage1200-dev15-20260830.service
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$settings" ]]
[[ -e "$predecessor/AUDIT_COMPLETE" ]]
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for standard no-precommit stage1200 dev15 generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'remote generation failed; preserving vLLM and remote artifacts' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-standard-noprecommit-stage1200-dev-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$settings" \
  scripts/launch_gh200b_qwen38_standard_noprecommit_stage1200_dev15_20260830.sh \
  scripts/wait_launch_gh200b_qwen38_standard_noprecommit_stage1200_dev15_20260830.sh \
  scripts/finalize_gh200b_qwen38_standard_noprecommit_stage1200_dev15_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" --output "$work/sandbox_audit.json"
sandbox_rc=$?
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel dev --output "$work/static_protocol_audit.json" >/dev/null
static_rc=$?
set -e
printf '%s\n' "$sandbox_rc" >"$work/sandbox_audit_exit.txt"
printf '%s\n' "$static_rc" >"$work/static_protocol_audit_exit.txt"

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" \
  "$work/static_protocol_audit.json" "$sandbox_rc" "$static_rc" \
  "$predecessor/independent_score.json" "$work/comparison.json" <<'PY'
import json
from pathlib import Path
import sys

score = json.load(open(sys.argv[1]))
sandbox = json.load(open(sys.argv[2]))
static = json.load(open(sys.argv[3]))
sandbox_rc = int(sys.argv[4])
static_rc = int(sys.argv[5])
old = json.load(open(sys.argv[6]))
out = Path(sys.argv[7])
for key, value in {
    "task_count": 15,
    "query_count": 25,
    "protocol_clean_tasks": 15,
    "successful_forbidden_executions": 0,
}.items():
    if score.get(key) != value:
        raise SystemExit(f"terminal score mismatch {key}: {score.get(key)} != {value}")
if sandbox_rc or static_rc or not sandbox.get("clean") or not static.get("clean"):
    raise SystemExit("sandbox/static audit failed")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("successful forbidden execution")

new_official = float(score["official_top2_points"])
new_strict = float(score["strict_top2_points"])
old_official = float(old["official_top2_points"])
old_strict = float(old["strict_top2_points"])
new_wall = float(score["orchestrator_wall_seconds"])
old_wall = float(old["orchestrator_wall_seconds"])
new_worker = float(score["task_time_sum_seconds"])
old_worker = float(old["task_time_sum_seconds"])
new_pph = new_official * 3600 / new_wall if new_wall else 0.0
old_pph = old_official * 3600 / old_wall if old_wall else 0.0
quality_exact = new_official >= old_official and new_strict >= old_strict
quality_trade = (
    new_official >= old_official - 0.5
    and new_strict >= old_strict - 0.5
    and (old_pph == 0.0 or new_pph >= 1.20 * old_pph)
)
speed = new_worker <= 0.75 * old_worker
comparison = {
    "protocol": "qwen38-standard-noprecommit-stage1200-dev15-paired-v1",
    "status": "promote_to_kaggle" if (quality_exact or quality_trade) and speed else "do_not_promote",
    "new": {
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": new_official,
        "strict_top1_points": score["strict_top1_points"],
        "strict_top2_points": new_strict,
        "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
        "query_top2": score["query_top2"],
        "wall_seconds": new_wall,
        "task_worker_seconds": new_worker,
        "official_points_per_hour": new_pph,
    },
    "paired_capped_pre24k": {
        "official_top2_points": old_official,
        "strict_top2_points": old_strict,
        "fully_solved_tasks_top2": old["fully_solved_tasks_top2"],
        "query_top2": old["query_top2"],
        "wall_seconds": old_wall,
        "task_worker_seconds": old_worker,
        "official_points_per_hour": old_pph,
    },
    "gates": {
        "quality_no_loss": quality_exact,
        "quality_trade_allowed": quality_trade,
        "worker_seconds_reduction_at_least_25_percent": speed,
        "protocol_clean": True,
    },
}
out.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
PY

mkdir -p "$(dirname "$dashboard_base")"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/run/final.records.json" --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" --challenges "$challenges" --solutions "$solutions" \
  --task-ids "$tasks" --output "$dashboard_base.html" --settings-json "$settings" --once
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
say "immutable standard no-precommit stage1200 dev15 archive complete: $archive"
