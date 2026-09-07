#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_id=architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_20260831
root=$repo/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
while [[ ! -e "$root/COMPLETE" ]]; do
  [[ ! -e "$root/FAILED" ]] || exit 13
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-remaining7-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/source" "$work/input"
rsync -a --checksum "$root/" "$work/run/"
for source in \
  scripts/launch_local3090_architects_llada_remaining7_fixedmerge_20260831.sh \
  scripts/finalize_local3090_architects_llada_remaining7_fixedmerge_20260831.sh \
  scripts/run_architects_llada_ttt_curve.py \
  scripts/score_architects_llada_holdout.py \
  scripts/analyze_llada_deployable_two_attempt_merges.py \
  docs/experiments/architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_plan_20260831.json; do
  cp --reflink=auto "$source" "$work/source/"
done
cp --reflink=auto "$challenges" "$work/input/arc-agi-2_evaluation_holdout30_challenges.json"
cp --reflink=auto "$adapter/SHA256SUMS" "$work/input/initial_adapter_SHA256SUMS"
sha256sum "$solutions" >"$work/input/SCORING_SOLUTIONS_SOURCE_SHA256"

for step in 0 16 64; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
done
python3 scripts/analyze_llada_deployable_two_attempt_merges.py \
  --llada-run "$work/run" --production-root "$primary" --solutions "$solutions" \
  --plan "$work/run/plan.json" --output-dir "$work/run/fixed_two_attempt_merges"

python3 - "$work/run" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
protocol = json.loads((root / "protocol.json").read_text())
merges = json.loads((root / "fixed_two_attempt_merges/two_attempt_merge_report.json").read_text())
policy = "production_1_llada_1"
fixed16 = merges["checkpoints"]["16"]["policies"][policy]
fixed64 = merges["checkpoints"]["64"]["policies"][policy]

checkpoint_timing = {}
for step in (0, 16, 64):
    rows = [next(cp for cp in task["checkpoints"] if cp["step"] == step) for task in run["task_reports"]]
    checkpoint_timing[str(step)] = {
        "inference_wall_seconds_sum": sum(row["wall_seconds"] for row in rows),
        "inference_wall_seconds_mean": statistics.mean(row["wall_seconds"] for row in rows),
        "task_elapsed_seconds_mean": statistics.mean(row["task_elapsed_seconds"] for row in rows),
        "task_elapsed_seconds_max": max(row["task_elapsed_seconds"] for row in rows),
    }
label_safe = (
    run["query_labels_used_for_training"] is False
    and protocol["solution_file_argument_supported"] is False
    and protocol["test_outputs_used_for_training"] is False
    and protocol["test_outputs_used_for_generation"] is False
)
memory_pass = run["cuda_peak_reserved_bytes"] <= 24696061952
no_losses = not fixed64["lost_query_keys_vs_production_top2"]
confirm_pass = label_safe and memory_pass and no_losses and fixed64["net_official_delta_vs_production_top2"] >= 0
summary = {
    "status": "complete",
    "label_safe": label_safe,
    "panel_is_unbiased": False,
    "panel_selection": "seven full30 tasks disjoint from both previous LLaDA panels",
    "fixed_policy": policy,
    "production_top2_baseline": merges["production_top2_baseline"],
    "fixed_step16": fixed16,
    "fixed_step64": fixed64,
    "checkpoint_timing": checkpoint_timing,
    "run_wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "l4_memory_gate_pass": memory_pass,
    "zero_lost_queries_at_step64": no_losses,
    "confirm_pass_for_actual_l4_smoke": confirm_pass,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
(root / "PROTOCOL_AUDIT.json").write_text(
    json.dumps(
        {
            "status": "pass" if label_safe else "fail",
            "plan_sha256": protocol["plan_sha256"],
            "challenge_sha256": protocol["challenges_sha256"],
            "query_labels_used_for_training": run["query_labels_used_for_training"],
            "test_outputs_used_for_training": protocol["test_outputs_used_for_training"],
            "test_outputs_used_for_generation": protocol["test_outputs_used_for_generation"],
            "offline_scorer_ran_after_generation_complete": True,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
if not label_safe:
    raise SystemExit("label-safety audit failed")
PY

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
