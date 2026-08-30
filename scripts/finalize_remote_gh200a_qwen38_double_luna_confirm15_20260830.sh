#!/usr/bin/env bash
set -Eeuo pipefail

# This is the only phase that opens holdout solutions. It independently scores
# the frozen-primary and final hybrid submissions, then audits and archives the
# already-terminal generation artifacts without feeding labels back to Qwen.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-double-luna-confirm15-20260830
eval_out=$repo/eval_out
root=$eval_out/qwen38_double_luna_confirm15_skill_c8_gh200a_20260830
archive=$eval_out/qwen38_double_luna_confirm15_archive_gh200a_20260830
status=$eval_out/qwen38_double_luna_confirm15_20260830.status
panel=$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_double_luna_confirm15_goal_plan_20260830.json
baseline=$bundle/prepared/baseline_primary_submission.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
sandbox_audit=$bundle/scripts/audit_opencode_sandbox_run.py
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
runtime_tool=$bundle/src/modules/arc_tools.py

[[ ! -e "$archive" ]]
[[ -s "$root/submission.json" && -s "$root/final.records.json" ]]
[[ -s "$baseline" && -s "$panel" && -s "$plan" && -s "$solutions" ]]

fail_audit() {
  rc=$?
  printf 'status=failed\nreason=independent_audit_failed\nrc=%s\nfailed_at=%s\n' \
    "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  printf '%s\n' "$(date -Is)" >"$eval_out/qwen38_double_luna_confirm15_20260830.AUDIT_FAILED" 2>/dev/null || true
  exit "$rc"
}
trap fail_audit ERR

python3 "$sandbox_audit" \
  --records "$root/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$root/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$root/sandbox_audit.json" >/dev/null
python3 "$static_audit" \
  --records "$root/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --output "$root/static_protocol_audit.json" >/dev/null

python3 - "$plan" "$panel" "$baseline" "$root/submission.json" \
  "$root/final.records.json" "$root/sandbox_audit.json" \
  "$root/static_protocol_audit.json" "$solutions" "$eval_out" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

(
    plan_path, panel_path, baseline_path, final_path, records_path,
    sandbox_path, static_path, solutions_path, eval_out,
) = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
panel = json.loads(panel_path.read_text())
baseline = json.loads(baseline_path.read_text())
final = json.loads(final_path.read_text())
records = json.loads(records_path.read_text())
sandbox = json.loads(sandbox_path.read_text())
static = json.loads(static_path.read_text())
solutions = json.loads(solutions_path.read_text())
task_ids = [str(value) for value in panel.get("dev_task_ids") or []]

if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel provenance mismatch")
if len(task_ids) != 15 or panel.get("query_count") != 25:
    raise SystemExit("panel cardinality mismatch")
if sandbox.get("clean") is not True:
    raise SystemExit("Bubblewrap sandbox audit failed")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("successful forbidden tool access detected")
if static.get("clean") is not True or static.get("task_count") != 15 or static.get("query_count") != 25:
    raise SystemExit("static solver/provenance audit failed")

metadata = records.get("metadata") or {}
record_panel = metadata.get("task_panel") or {}
expected_panel_sha = hashlib.sha256(panel_path.read_bytes()).hexdigest()
if record_panel.get("manifest_sha256") != expected_panel_sha or record_panel.get("task_ids") != task_ids:
    raise SystemExit("recorded task panel mismatch")
required_settings = {
    "structured_synthesis_prompt": True,
    "single_code_only": True,
    "code_only_phase2_prompt": True,
    "prompt_only_test_inputs": True,
    "detailed_training_feedback": True,
    "stop_on_training_pass": False,
    "max_unmodified_solver_steps": 6,
    "model_id": "qwen38-nvfp4",
    "sandboxed": True,
    "sandbox_network_mode": "isolated",
}
for key, expected in required_settings.items():
    if metadata.get(key) != expected:
        raise SystemExit(f"generation setting mismatch: {key}={metadata.get(key)!r}")

rows = records.get("records") or []
observed_tasks = {str(row.get("task_id")) for row in rows if isinstance(row, dict)}
if observed_tasks != set(task_ids) or len(rows) != 25:
    raise SystemExit("terminal records do not cover all 15 tasks/25 queries")
if any(not (row.get("audit") or {}).get("protocol_clean") for row in rows):
    raise SystemExit("one or more generated records are not protocol-clean")

def score(submission):
    task_rows = []
    exact_queries = 0
    points = 0.0
    for task_id in task_ids:
        predicted = submission.get(task_id)
        truth = solutions.get(task_id)
        if not isinstance(predicted, list) or len(predicted) != len(truth):
            raise SystemExit(f"submission query mismatch: {task_id}")
        hits = []
        for row, expected in zip(predicted, truth):
            hit1 = row.get("attempt_1") == expected
            hit2 = row.get("attempt_2") == expected
            hits.append(bool(hit1 or hit2))
        task_points = sum(hits) / len(hits)
        exact_queries += sum(hits)
        points += task_points
        task_rows.append({
            "task_id": task_id,
            "query_count": len(hits),
            "query_hits": hits,
            "query_hit_count": sum(hits),
            "official_top2_points": task_points,
            "fully_solved_top2": all(hits),
        })
    return {
        "official_top2_points": points,
        "official_task_macro_top2": points / len(task_ids),
        "query_top2": exact_queries,
        "query_count": 25,
        "fully_solved_tasks_top2": sum(row["fully_solved_top2"] for row in task_rows),
        "tasks": task_rows,
    }

# Candidate order and contents of the frozen first attempt are immutable.
for task_id in task_ids:
    if len(final[task_id]) != len(baseline[task_id]):
        raise SystemExit(f"final query count drift: {task_id}")
    for test_index, (before, after) in enumerate(zip(baseline[task_id], final[task_id])):
        if before.get("attempt_1") != after.get("attempt_1"):
            raise SystemExit(f"frozen attempt_1 changed: {task_id}/{test_index}")

baseline_score = score(baseline)
final_score = score(final)
if not math.isclose(baseline_score["official_top2_points"], 22 / 3, rel_tol=0, abs_tol=1e-12):
    raise SystemExit(f"frozen Qwen primary score drifted: {baseline_score['official_top2_points']}")
if final_score["official_top2_points"] + 1e-12 < baseline_score["official_top2_points"]:
    raise SystemExit("additive hybrid regressed despite frozen first attempts")
target = float(plan["primary_metric"]["success_threshold_points"])
achieved = final_score["official_top2_points"] + 1e-12 >= target

comparison = {
    "protocol": "qwen38-double-luna-confirm15-v1",
    "status": "audited",
    "goal": {
        "luna_baseline_points": 5.5,
        "target_points": target,
        "target_multiplier": 2.0,
        "achieved": achieved,
        "achieved_multiplier_over_luna": final_score["official_top2_points"] / 5.5,
    },
    "frozen_qwen_primary": baseline_score,
    "final_hybrid": final_score,
    "delta_over_frozen_qwen_primary": final_score["official_top2_points"] - baseline_score["official_top2_points"],
    "attempt_1_preserved_byte_identically": True,
    "protocol_clean_task_count": 15,
    "successful_forbidden_executions": 0,
    "solution_file_first_read_after_generation": True,
    "solution_feedback_retries": 0,
    "panel_manifest_sha256": expected_panel_sha,
}
(eval_out / "qwen38_double_luna_confirm15_20260830.comparison.json").write_text(
    json.dumps(comparison, indent=2, sort_keys=True) + "\n"
)
(eval_out / "qwen38_double_luna_confirm15_20260830.comparison.md").write_text(
    "# Qwen3.8 doubled-Luna confirm15 goal\n\n"
    f"Audited final score: **{final_score['official_top2_points']:.6g}/15** "
    f"({final_score['query_top2']}/25 exact queries).\n\n"
    f"Luna baseline: 5.5/15; doubled target: 11.0/15; achieved: **{str(achieved).lower()}**.\n\n"
    f"Frozen Qwen primary: {baseline_score['official_top2_points']:.6g}/15. "
    f"Additive lift: {comparison['delta_over_frozen_qwen_primary']:+.6g}.\n\n"
    "All 15 tasks passed the label-free panel, Bubblewrap, protocol, and static-source audits.\n"
)
(Path(sys.argv[-1]) / "qwen38_double_luna_confirm15_20260830.baseline_score.json").write_text(
    json.dumps(baseline_score, indent=2, sort_keys=True) + "\n"
)
(Path(sys.argv[-1]) / "qwen38_double_luna_confirm15_20260830.final_score.json").write_text(
    json.dumps(final_score, indent=2, sort_keys=True) + "\n"
)
PY

touch "$root/AUDIT_COMPLETE"
staging=$(mktemp -d "$eval_out/.qwen38-double-luna-confirm15.partial.XXXXXX")
cleanup() {
  if [[ -n "${staging:-}" && -d "$staging" ]]; then
    rm -rf -- "$staging"
  fi
}
trap cleanup EXIT
mkdir -p "$staging/run" "$staging/bundle" "$staging/result"
cp -a "$root/." "$staging/run/"
cp -a "$bundle/." "$staging/bundle/"
cp --reflink=auto "$eval_out/qwen38_double_luna_confirm15_20260830.comparison.json" "$staging/result/"
cp --reflink=auto "$eval_out/qwen38_double_luna_confirm15_20260830.comparison.md" "$staging/result/"
cp --reflink=auto "$eval_out/qwen38_double_luna_confirm15_20260830.baseline_score.json" "$staging/result/"
cp --reflink=auto "$eval_out/qwen38_double_luna_confirm15_20260830.final_score.json" "$staging/result/"
touch "$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 \
  | sort -z | xargs -0 sha256sum >.SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$staging"
mv "$staging" "$archive"
staging=
trap - EXIT
printf 'archive=%s\nfinished_at=%s\n' "$archive" "$(date -Is)"
