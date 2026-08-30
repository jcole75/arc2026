#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_eval=/home/ubuntu/arc2026/eval_out
remote_control=$remote_eval/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_control_c4_gh200a_20260829
remote_skill=$remote_eval/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_skill_c4_gh200a_20260829
remote_complete=$remote_eval/qwen38_arc2_skill_v1_disjoint8_ab.COMPLETE
remote_status=$remote_eval/qwen38_arc2_skill_v1_disjoint8_ab.status
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v1-disjoint8-ab-retry1-20260829
archive_parent=/media/jcole75/8T/arc2026-runs
archive=$archive_parent/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_ab_gh200a_20260829
plan=$repo/docs/experiments/qwen38_arc2_skill_v1_disjoint8_ab_plan_20260829.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable A/B archive: $archive"
  exit 0
fi
if [[ -e "$archive" ]]; then
  say "partial final archive already exists; refusing overwrite: $archive" >&2
  exit 12
fi
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_complete'"; then
  say 'matched A/B is not complete yet'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_status' && cat '$remote_status' || true"
  exit 3
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_control/final.records.json' && test -s '$remote_skill/final.records.json'"

staging=$(mktemp -d "$archive_parent/.arc2-skill-v1-ab.partial.XXXXXX")
cleanup() {
  if [[ -n "${staging:-}" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
mkdir -p "$staging/control" "$staging/skill" "$staging/bundle"
rsync -a --protect-args "$host:$remote_control/" "$staging/control/"
rsync -a --protect-args "$host:$remote_skill/" "$staging/skill/"
rsync -a --protect-args "$host:$remote_bundle/" "$staging/bundle/"
cp --reflink=auto "$plan" "$staging/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$staging/control/final.records.json" \
  --solutions "$solutions" \
  --output "$staging/control/independent_score.json"
.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$staging/skill/final.records.json" \
  --solutions "$solutions" \
  --output "$staging/skill/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$staging/control/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$staging/control/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$staging/control/sandbox_audit.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$staging/skill/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$staging/skill/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$staging/skill/sandbox_audit.json"

.venv/bin/python - "$staging" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads(next(root.glob("qwen38_arc2_skill_v1_disjoint8_ab_plan_*.json")).read_text())
expected_tasks = plan["panel"]["task_ids"]

def load_arm(name):
    arm = root / name
    score = json.loads((arm / "independent_score.json").read_text())
    audit = json.loads((arm / "sandbox_audit.json").read_text())
    payload = json.loads((arm / "final.records.json").read_text())
    records = payload.get("records") or []
    by_task = {}
    for record in records:
        by_task.setdefault(str(record.get("task_id")), record)
    if sorted(by_task) != sorted(expected_tasks):
        raise SystemExit(f"{name}: task manifest mismatch")
    for key, expected in {
        "task_count": 8,
        "query_count": 13,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
    }.items():
        if score.get(key) != expected:
            raise SystemExit(f"{name}: {key}={score.get(key)!r}, expected {expected!r}")
    if audit.get("clean") is not True:
        raise SystemExit(f"{name}: sandbox audit is not clean")
    return {
        "official_top2_points": score["official_top2_points"],
        "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
        "query_top2": score["query_top2"],
        "strict_top2_points": score["strict_top2_points"],
        "training_pass_tasks": sum(r.get("training_ok_final") is True for r in by_task.values()),
        "untouched_solver_tasks": sorted(
            task for task, record in by_task.items()
            if "NotImplementedError" in str(record.get("solver_source_final") or "")
        ),
        "orchestrator_wall_seconds": score.get("orchestrator_wall_seconds"),
        "tasks": {row["task_id"]: row for row in score["tasks"]},
        "protocol_clean": True,
    }

control = load_arm("control")
skill = load_arm("skill")
delta = skill["official_top2_points"] - control["official_top2_points"]
if delta > 0 and skill["fully_solved_tasks_top2"] >= control["fully_solved_tasks_top2"]:
    verdict = "improvement"
elif delta < 0:
    verdict = "regression"
else:
    verdict = "inconclusive"
paired = []
for task_id in expected_tasks:
    c = control["tasks"][task_id]
    s = skill["tasks"][task_id]
    paired.append({
        "task_id": task_id,
        "control_top2_points": c["top2_points"],
        "skill_top2_points": s["top2_points"],
        "delta": s["top2_points"] - c["top2_points"],
    })
comparison = {
    "status": "complete",
    "verdict": verdict,
    "official_top2_points_delta": delta,
    "control": {k: v for k, v in control.items() if k != "tasks"},
    "skill_v1": {k: v for k, v in skill.items() if k != "tasks"},
    "paired_tasks": paired,
    "plan": plan["experiment"],
}
(root / "comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
lines = [
    "# Qwen3.8 ARC-2 executable-induction skill-v1 A/B",
    "",
    f"Verdict: **{verdict}**",
    "",
    "| arm | official top-2 points | fully solved | exact queries | training pass tasks |",
    "|---|---:|---:|---:|---:|",
    f"| control | {control['official_top2_points']} | {control['fully_solved_tasks_top2']} | {control['query_top2']}/13 | {control['training_pass_tasks']}/8 |",
    f"| skill-v1 | {skill['official_top2_points']} | {skill['fully_solved_tasks_top2']} | {skill['query_top2']}/13 | {skill['training_pass_tasks']}/8 |",
    "",
    f"Official top-2 point delta (skill minus control): {delta:+g}.",
    "Both arms passed the independent protocol and sandbox-integrity gates.",
    "",
]
(root / "comparison.md").write_text("\n".join(lines))
print(json.dumps(comparison, indent=2, sort_keys=True))
PY

# The temporary manifest is explicitly excluded from find's input set.
# shellcheck disable=SC2094
(cd "$staging" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 \
  | sort -z | xargs -0 sha256sum >.SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
touch "$staging/AUDIT_COMPLETE"
mv "$staging" "$archive"
staging=
trap - EXIT
say "immutable matched A/B archive complete: $archive"
