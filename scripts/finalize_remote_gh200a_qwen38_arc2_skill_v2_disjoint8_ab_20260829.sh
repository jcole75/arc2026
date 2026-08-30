#!/usr/bin/env bash
set -Eeuo pipefail

# This finalizer runs on GH200A after both matched arms finish.  It reads the
# solution file only in the independent scorer, never in the agent runner,
# and refuses to publish an archive if any protocol/static audit fails.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v2-disjoint8-ab-20260829
eval_out=$repo/eval_out
control_root=$eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_control_c4_gh200a_20260829
skill_root=$eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_skill_c4_gh200a_20260829
complete=$eval_out/qwen38_arc2_skill_v2_disjoint8_ab.COMPLETE
status=$eval_out/qwen38_arc2_skill_v2_disjoint8_ab.status
plan=$bundle/docs/experiments/qwen38_arc2_skill_v2_disjoint8_ab_plan_20260829.json
panel=$bundle/docs/experiments/arc2_skill_v2_disjoint8_panel_20260829.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
scorer=$bundle/scripts/independent_rescore_opencode_records.py
sandbox_audit=$bundle/scripts/audit_opencode_sandbox_run.py
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
runtime_tool=$bundle/src/modules/arc_tools.py
archive=$eval_out/qwen38_arc2_skill_v2_disjoint8_ab_archive_gh200a_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

if [[ -e "$archive" ]]; then
  say "refusing to overwrite existing v2 archive: $archive" >&2
  exit 12
fi
[[ -s "$control_root/final.records.json" && -s "$skill_root/final.records.json" ]]
[[ -s "$plan" && -s "$panel" && -s "$challenges" && -s "$solutions" ]]
[[ -f "$scorer" && -f "$sandbox_audit" && -f "$static_audit" && -f "$runtime_tool" ]]

fail_audit() {
  rc=$?
  printf 'status=failed\nreason=independent_audit_failed\nrc=%s\nfailed_at=%s\n' \
    "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  printf '%s\n' "$(date -Is)" >"$eval_out/qwen38_arc2_skill_v2_disjoint8_ab.AUDIT_FAILED" 2>/dev/null || true
  exit "$rc"
}
trap fail_audit ERR

python3 "$scorer" \
  --records "$control_root/final.records.json" \
  --solutions "$solutions" \
  --output "$control_root/independent_score.json"
python3 "$scorer" \
  --records "$skill_root/final.records.json" \
  --solutions "$solutions" \
  --output "$skill_root/independent_score.json"
python3 "$sandbox_audit" \
  --records "$control_root/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$control_root/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$control_root/sandbox_audit.json"
python3 "$sandbox_audit" \
  --records "$skill_root/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$skill_root/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$skill_root/sandbox_audit.json"
python3 "$static_audit" \
  --records "$control_root/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --output "$control_root/static_protocol_audit.json"
python3 "$static_audit" \
  --records "$skill_root/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --output "$skill_root/static_protocol_audit.json"

python3 - "$plan" "$panel" "$control_root" "$skill_root" "$eval_out" <<'PY'
import json
from pathlib import Path
import sys

plan_path, panel_path, control_path, skill_path, eval_out = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
panel = json.loads(panel_path.read_text())
expected = [str(value) for value in panel.get("dev_task_ids") or []]
if plan.get("panel", {}).get("task_ids") != expected:
    raise SystemExit("plan/panel task IDs differ")
if plan.get("panel", {}).get("manifest_sha256") != __import__("hashlib").sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel manifest SHA-256 mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel selection is not label-free")

def load_arm(path: Path, arm_name: str) -> dict:
    score = json.loads((path / "independent_score.json").read_text())
    sandbox = json.loads((path / "sandbox_audit.json").read_text())
    static = json.loads((path / "static_protocol_audit.json").read_text())
    records_payload = json.loads((path / "final.records.json").read_text())
    metadata = records_payload.get("metadata") or {}
    task_panel = metadata.get("task_panel") or {}
    if sorted(str(row.get("task_id")) for row in score.get("tasks") or []) != sorted(expected):
        raise SystemExit(f"{arm_name}: score task manifest mismatch")
    for key, wanted in {
        "task_count": 8,
        "query_count": 13,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
    }.items():
        if score.get(key) != wanted:
            raise SystemExit(f"{arm_name}: {key}={score.get(key)!r}, expected {wanted!r}")
    if sandbox.get("clean") is not True:
        raise SystemExit(f"{arm_name}: sandbox audit is not clean")
    if static.get("clean") is not True:
        raise SystemExit(f"{arm_name}: static code audit is not clean")
    if task_panel.get("task_ids") != expected:
        raise SystemExit(f"{arm_name}: recorded panel task IDs mismatch")
    if task_panel.get("manifest_sha256") != __import__("hashlib").sha256(panel_path.read_bytes()).hexdigest():
        raise SystemExit(f"{arm_name}: recorded panel manifest mismatch")
    if metadata.get("stop_on_training_pass") is not False:
        raise SystemExit(f"{arm_name}: training-pass stop was enabled")
    if int(metadata.get("max_unmodified_solver_steps", -1)) != 6:
        raise SystemExit(f"{arm_name}: six-step untouched-stub bound missing")
    return {
        "official_top2_points": score["official_top2_points"],
        "official_task_macro_top2": score["official_task_macro_top2"],
        "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
        "query_top2": score["query_top2"],
        "strict_top2_points": score["strict_top2_points"],
        "strict_task_macro_top2": score["strict_task_macro_top2"],
        "training_pass_tasks": sum(
            row.get("training_ok_final") is True
            for row in records_payload.get("records") or []
            if isinstance(row, dict)
        ),
        "orchestrator_wall_seconds": score.get("orchestrator_wall_seconds"),
        "tasks": {row["task_id"]: row for row in score["tasks"]},
    }

control = load_arm(control_path, "control")
skill = load_arm(skill_path, "skill_v2")
delta = skill["official_top2_points"] - control["official_top2_points"]
if delta > 0 and skill["fully_solved_tasks_top2"] >= control["fully_solved_tasks_top2"]:
    verdict = "improvement"
elif delta < 0:
    verdict = "regression"
else:
    verdict = "inconclusive"
paired = []
for task_id in expected:
    c = control["tasks"][task_id]
    s = skill["tasks"][task_id]
    paired.append(
        {
            "task_id": task_id,
            "control_top2_points": c["top2_points"],
            "skill_v2_top2_points": s["top2_points"],
            "delta": s["top2_points"] - c["top2_points"],
        }
    )
comparison = {
    "protocol": "arc2-skill-v2-disjoint8-ab",
    "status": "audited",
    "verdict": verdict,
    "official_top2_points_delta": delta,
    "control": {key: value for key, value in control.items() if key != "tasks"},
    "skill_v2": {key: value for key, value in skill.items() if key != "tasks"},
    "paired_tasks": paired,
    "plan": plan["experiment"],
    "static_test_grid_and_index_audit": "required_and_clean",
    "solution_file_used_only_by_independent_scorer": True,
}
(eval_out / "qwen38_arc2_skill_v2_disjoint8_ab.comparison.json").write_text(
    json.dumps(comparison, indent=2, sort_keys=True) + "\n"
)
(eval_out / "qwen38_arc2_skill_v2_disjoint8_ab.comparison.md").write_text(
    "# Qwen3.8 ARC-2 executable-induction skill-v2 A/B\n\n"
    f"Verdict: **{verdict}**\n\n"
    "| arm | official top-2 points | strict top-2 points | fully solved | exact queries |\n"
    "|---|---:|---:|---:|---:|\n"
    f"| control | {control['official_top2_points']} | {control['strict_top2_points']} | {control['fully_solved_tasks_top2']} | {control['query_top2']}/13 |\n"
    f"| skill-v2 | {skill['official_top2_points']} | {skill['strict_top2_points']} | {skill['fully_solved_tasks_top2']} | {skill['query_top2']}/13 |\n\n"
    f"Official top-2 point delta (skill-v2 minus control): {delta:+g}.\n"
)
PY

# Mark both roots audited, then make one immutable remote archive.  The outer
# checksum excludes only itself and is verified before making the archive read-only.
touch "$control_root/AUDIT_COMPLETE" "$skill_root/AUDIT_COMPLETE"
staging=$(mktemp -d "$eval_out/.arc2-skill-v2-ab.partial.XXXXXX")
cleanup() {
  if [[ -n "${staging:-}" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
mkdir -p "$staging/control" "$staging/skill" "$staging/bundle" "$staging/plan"
cp -a "$control_root/." "$staging/control/"
cp -a "$skill_root/." "$staging/skill/"
cp -a "$bundle/." "$staging/bundle/"
cp --reflink=auto "$plan" "$staging/plan/"
cp --reflink=auto "$panel" "$staging/plan/"
cp --reflink=auto "$eval_out/qwen38_arc2_skill_v2_disjoint8_ab.comparison.json" "$staging/"
cp --reflink=auto "$eval_out/qwen38_arc2_skill_v2_disjoint8_ab.comparison.md" "$staging/"
touch "$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 \
  | sort -z | xargs -0 sha256sum >.SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
say "immutable v2 A/B archive complete: $archive"
