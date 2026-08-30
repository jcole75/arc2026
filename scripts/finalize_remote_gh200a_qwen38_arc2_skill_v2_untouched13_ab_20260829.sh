#!/usr/bin/env bash
set -Eeuo pipefail

# Finalize the matched Qwen-specific untouched13 replication only after both arms finish.
# The agent never receives the solution file.  It is opened below solely by
# the independent scorer, after generation, and all static/sandbox/provenance
# checks must pass before an immutable archive is published.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v2-untouched13-ab-20260829
eval_out=$repo/eval_out
control_root=$eval_out/qwen38_27b_nvfp4_arc2_skill_v2_untouched13_control_c4_gh200a_20260829
skill_root=$eval_out/qwen38_27b_nvfp4_arc2_skill_v2_untouched13_skill_c4_gh200a_20260829
status=$eval_out/qwen38_arc2_skill_v2_untouched13_ab.status
plan=$bundle/docs/experiments/qwen38_arc2_skill_v2_untouched13_ab_plan_20260829.json
panel=$bundle/docs/experiments/arc2_skill_v2_untouched13_panel_20260829.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
scorer=$bundle/scripts/independent_rescore_opencode_records.py
sandbox_audit=$bundle/scripts/audit_opencode_sandbox_run.py
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
runtime_tool=$bundle/src/modules/arc_tools.py
archive=$eval_out/qwen38_arc2_skill_v2_untouched13_ab_archive_gh200a_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

if [[ -e "$archive" ]]; then
  say "refusing to overwrite existing untouched13 archive: $archive" >&2
  exit 12
fi
[[ -s "$control_root/final.records.json" && -s "$skill_root/final.records.json" ]]
[[ -s "$plan" && -s "$panel" && -s "$challenges" && -s "$solutions" ]]
[[ -f "$scorer" && -f "$sandbox_audit" && -f "$static_audit" && -f "$runtime_tool" ]]

fail_audit() {
  rc=$?
  printf 'status=failed\nreason=independent_audit_failed\nrc=%s\nfailed_at=%s\n' \
    "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  printf '%s\n' "$(date -Is)" >"$eval_out/qwen38_arc2_skill_v2_untouched13_ab.AUDIT_FAILED" 2>/dev/null || true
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
import hashlib
import json
from pathlib import Path
import sys

plan_path, panel_path, control_path, skill_path, eval_out = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
panel = json.loads(panel_path.read_text())
expected = [str(value) for value in panel.get("dev_task_ids") or []]
challenges = json.loads(Path("/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json").read_text())
challenge_sha = hashlib.sha256(
    Path("/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json").read_bytes()
).hexdigest()
panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
if plan.get("panel", {}).get("task_ids") != expected:
    raise SystemExit("plan/panel task IDs differ")
if plan.get("panel", {}).get("manifest_sha256") != panel_sha:
    raise SystemExit("plan/panel manifest SHA-256 mismatch")
if panel.get("source", {}).get("sha256") != challenge_sha:
    raise SystemExit("panel challenge SHA-256 mismatch")
excluded = [
    str(task_id)
    for group in panel.get("excluded_task_sets") or []
    for task_id in group.get("task_ids") or []
]
expected_from_challenges = [task_id for task_id in challenges if task_id not in set(excluded)]
if expected != expected_from_challenges or len(expected) != 13:
    raise SystemExit("untouched13 challenge-only selection or exclusion provenance mismatch")
if len(expected) != 13 or int(panel.get("task_count", -1)) != 13:
    raise SystemExit("untouched13 task count mismatch")
if int(panel.get("query_count", -1)) != 21:
    raise SystemExit("untouched13 query count mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel selection is not label-free")

def load_arm(path: Path, arm_name: str, structured: bool) -> dict:
    score = json.loads((path / "independent_score.json").read_text())
    sandbox = json.loads((path / "sandbox_audit.json").read_text())
    static = json.loads((path / "static_protocol_audit.json").read_text())
    records_payload = json.loads((path / "final.records.json").read_text())
    metadata = records_payload.get("metadata") or {}
    task_panel = metadata.get("task_panel") or {}
    scored_tasks = [str(row.get("task_id")) for row in score.get("tasks") or []]
    observed_tasks = sorted({str(row.get("task_id")) for row in records_payload.get("records") or [] if isinstance(row, dict)})
    if sorted(scored_tasks) != sorted(expected) or sorted(observed_tasks) != sorted(expected):
        raise SystemExit(f"{arm_name}: task manifest mismatch")
    for key, wanted in {
        "task_count": 13,
        "query_count": 21,
        "protocol_clean_tasks": 13,
        "successful_forbidden_executions": 0,
    }.items():
        if score.get(key) != wanted:
            raise SystemExit(f"{arm_name}: {key}={score.get(key)!r}, expected {wanted!r}")
    if sandbox.get("clean") is not True:
        raise SystemExit(f"{arm_name}: sandbox audit is not clean")
    if static.get("clean") is not True:
        raise SystemExit(f"{arm_name}: static code audit is not clean")
    if task_panel.get("task_ids") != expected or task_panel.get("manifest_sha256") != panel_sha:
        raise SystemExit(f"{arm_name}: recorded panel provenance mismatch")
    if task_panel.get("challenge_sha256") != challenge_sha:
        raise SystemExit(f"{arm_name}: recorded challenge provenance mismatch")
    for key, wanted in {
        "stop_on_training_pass": False,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
        "prompt_only_test_inputs": True,
        "sandboxed": True,
        "sandbox_network_mode": "isolated",
        "concurrency": 4,
        "context_size": 65536,
        "output_limit": 32768,
        "max_unmodified_solver_steps": 6,
    }.items():
        if metadata.get(key) != wanted:
            raise SystemExit(f"{arm_name}: {key}={metadata.get(key)!r}, expected {wanted!r}")
    if metadata.get("base_urls") != ["http://127.0.0.1:8000"]:
        raise SystemExit(f"{arm_name}: unexpected model endpoint")
    if bool(metadata.get("structured_synthesis_prompt")) != structured:
        raise SystemExit(f"{arm_name}: structured-prompt provenance mismatch")
    if structured:
        if metadata.get("arc2_agent_skill_version") != "arc2-executable-induction-v1":
            raise SystemExit(f"{arm_name}: wrong skill version")
        if metadata.get("arc2_agent_skill_sha256") != "1882495ccff818371b0bf5af1b8e6d7243a47de4f7bc33f6675b2a27f1c2110b":
            raise SystemExit(f"{arm_name}: wrong skill hash")
    elif metadata.get("arc2_agent_skill_version") is not None or metadata.get("arc2_agent_skill_sha256") is not None:
        raise SystemExit(f"{arm_name}: control unexpectedly carries skill provenance")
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
        "untouched_solver_tasks": sum(
            (row.get("solver_source_initial") == row.get("solver_source_final"))
            for row in records_payload.get("records") or []
            if isinstance(row, dict)
        ),
        "orchestrator_wall_seconds": score.get("orchestrator_wall_seconds"),
        "tasks": {row["task_id"]: row for row in score["tasks"]},
    }

control = load_arm(control_path, "control", False)
skill = load_arm(skill_path, "skill_v2", True)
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
    paired.append({
        "task_id": task_id,
        "control_top2_points": c["top2_points"],
        "skill_v2_top2_points": s["top2_points"],
        "delta": s["top2_points"] - c["top2_points"],
    })
comparison = {
    "protocol": "arc2-skill-v2-untouched13-replication-ab",
    "status": "audited",
    "verdict": verdict,
    "official_top2_points_delta": delta,
    "control": {key: value for key, value in control.items() if key != "tasks"},
    "skill_v2": {key: value for key, value in skill.items() if key != "tasks"},
    "paired_tasks": paired,
    "plan": plan["experiment"],
    "replicates_positive_disjoint8_qwen_result": True,
    "untouched13_selection_excludes_luna_and_prior_qwen_panels": True,
    "qwen_specific_not_universal_promotion": True,
    "static_test_grid_and_index_audit": "required_and_clean",
    "solution_file_used_only_by_independent_scorer": True,
}
(eval_out / "qwen38_arc2_skill_v2_untouched13_ab.comparison.json").write_text(
    json.dumps(comparison, indent=2, sort_keys=True) + "\n"
)
(eval_out / "qwen38_arc2_skill_v2_untouched13_ab.comparison.md").write_text(
    "# Qwen3.8 ARC-2 executable-induction skill-v2 untouched13 replication\n\n"
    f"Verdict: **{verdict}**\n\n"
    "This is a Qwen-specific replication of the earlier disjoint8 result; it is not a universal skill promotion.\n\n"
    "| arm | official top-2 points | strict top-2 points | fully solved | exact queries |\n"
    "|---|---:|---:|---:|---:|\n"
    f"| control | {control['official_top2_points']} | {control['strict_top2_points']} | {control['fully_solved_tasks_top2']} | {control['query_top2']}/21 |\n"
    f"| skill-v2 | {skill['official_top2_points']} | {skill['strict_top2_points']} | {skill['fully_solved_tasks_top2']} | {skill['query_top2']}/21 |\n\n"
    f"Official top-2 point delta (skill-v2 minus control): {delta:+g}.\n"
)
PY

touch "$control_root/AUDIT_COMPLETE" "$skill_root/AUDIT_COMPLETE"
staging=$(mktemp -d "$eval_out/.arc2-skill-v2-untouched13-ab.partial.XXXXXX")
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
cp --reflink=auto "$eval_out/qwen38_arc2_skill_v2_untouched13_ab.comparison.json" "$staging/"
cp --reflink=auto "$eval_out/qwen38_arc2_skill_v2_untouched13_ab.comparison.md" "$staging/"
touch "$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 \
  | sort -z | xargs -0 sha256sum >.SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
say "immutable untouched13 A/B archive complete: $archive"
