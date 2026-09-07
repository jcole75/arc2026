#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_20260831
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
primary_archive=${primary%/full30_pre32k}
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831
reference_plan=$repo/docs/experiments/architects_llada_ttt_curve_confirm15_r4_b8_gh200b_plan_20260831.json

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

work=$(mktemp -d /tmp/architects-llada-step16-ttt-hard8-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/source" "$work/input"
rsync -a --checksum "$root/" "$work/run/"
cp --reflink=auto scripts/launch_local3090_architects_llada_nvarc_v2_step16_ttt_hard8_curve_20260831.sh "$work/source/"
cp --reflink=auto scripts/finalize_local3090_architects_llada_nvarc_v2_step16_ttt_hard8_curve_20260831.sh "$work/source/"
cp --reflink=auto scripts/run_architects_llada_ttt_curve.py "$work/source/"
cp --reflink=auto scripts/score_architects_llada_holdout.py "$work/source/"
cp --reflink=auto scripts/analyze_llada_against_production.py "$work/source/"
cp --reflink=auto docs/experiments/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_plan_20260831.json "$work/source/"
cp --reflink=auto "$reference_plan" "$work/source/"
cp --reflink=auto "$challenges" "$work/input/arc-agi-2_evaluation_holdout30_challenges.json"
cp --reflink=auto "$adapter/adapter_config.json" "$work/input/initial_adapter_config.json"
cp --reflink=auto "$adapter/checkpoint_receipt.json" "$work/input/initial_adapter_checkpoint_receipt.json"
cp --reflink=auto "$adapter/SHA256SUMS" "$work/input/initial_adapter_SHA256SUMS"
cp --reflink=auto "$primary_archive/SHA256SUMS" "$work/input/production_primary_archive_SHA256SUMS"
sha256sum "$solutions" >"$work/input/SCORING_SOLUTIONS_SOURCE_SHA256"

for step in 0 5 16 64 128; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
  python3 scripts/analyze_llada_against_production.py \
    --llada-submission "$work/run/submission_step_${step}.json" --production-root "$primary" \
    --solutions "$solutions" --plan "$work/run/plan.json" \
    --output "$work/run/production_union_step_${step}.json"
done

python3 - "$work/run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
steps = (5, 16, 64, 128)
baseline = json.loads((root / "submission_step_0.json").read_text())
for step in steps:
    adapted = json.loads((root / f"submission_step_{step}.json").read_text())
    if sorted(adapted) != sorted(baseline):
        raise SystemExit(f"paired submission task drift at step {step}")
    merged = {}
    for task_id in baseline:
        if len(baseline[task_id]) != len(adapted[task_id]):
            raise SystemExit(f"paired submission query drift at {task_id}/step{step}")
        merged[task_id] = []
        for base_row, adapted_row in zip(baseline[task_id], adapted[task_id], strict=True):
            merged[task_id].append(
                {
                    "attempt_1": base_row["attempt_1"],
                    "attempt_2": adapted_row["attempt_1"],
                }
            )
    (root / f"submission_paired_top1_step0_step{step}.json").write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n"
    )
PY

for step in 5 16 64 128; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_paired_top1_step0_step${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_paired_top1_step0_step${step}.json"
  python3 scripts/analyze_llada_against_production.py \
    --llada-submission "$work/run/submission_paired_top1_step0_step${step}.json" --production-root "$primary" \
    --solutions "$solutions" --plan "$work/run/plan.json" \
    --output "$work/run/production_union_paired_top1_step0_step${step}.json"
done

python3 - "$work/run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
protocol = json.loads((root / "protocol.json").read_text())
steps = (0, 5, 16, 64, 128)

curve = {}
for step in steps:
    score = json.loads((root / f"independent_score_step_{step}.json").read_text())
    union = json.loads((root / f"production_union_step_{step}.json").read_text())
    if score["official_top2_points"] != union["llada_top2_points"]:
        raise SystemExit(f"independent score mismatch at step {step}")
    curve[str(step)] = {
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "exact_top1_task_ids": score["exact_top1_task_ids"],
        "exact_top2_task_ids": score["exact_top2_task_ids"],
        "query_hits_top1": score["query_hits_top1"],
        "query_hits_top2": score["query_hits_top2"],
        "production_union_points": union["candidate_bank_union_points"],
        "production_union_delta": union["official_union_delta"],
        "new_union_exact_tasks": union["new_union_exact_tasks"],
    }

paired = {}
for step in steps[1:]:
    score = json.loads((root / f"independent_score_paired_top1_step0_step{step}.json").read_text())
    union = json.loads((root / f"production_union_paired_top1_step0_step{step}.json").read_text())
    if score["official_top2_points"] != union["llada_top2_points"]:
        raise SystemExit(f"paired independent score mismatch at step {step}")
    paired[str(step)] = {
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "exact_top1_task_ids": score["exact_top1_task_ids"],
        "exact_top2_task_ids": score["exact_top2_task_ids"],
        "query_hits_top1": score["query_hits_top1"],
        "query_hits_top2": score["query_hits_top2"],
        "production_union_points": union["candidate_bank_union_points"],
        "production_union_delta": union["official_union_delta"],
        "new_union_exact_tasks": union["new_union_exact_tasks"],
    }

best_raw_step = max(
    steps,
    key=lambda step: (
        curve[str(step)]["production_union_delta"],
        curve[str(step)]["official_top2_points"],
        curve[str(step)]["query_hits_top2"],
        -step,
    ),
)
best_paired_step = max(
    steps[1:],
    key=lambda step: (
        paired[str(step)]["production_union_delta"],
        paired[str(step)]["official_top2_points"],
        paired[str(step)]["query_hits_top2"],
        -step,
    ),
)
baseline_points = curve["0"]["official_top2_points"]
best_paired = paired[str(best_paired_step)]
label_safe = (
    run["query_labels_used_for_training"] is False
    and protocol["solution_file_argument_supported"] is False
    and protocol["test_outputs_used_for_training"] is False
    and protocol["test_outputs_used_for_generation"] is False
)
memory_pass = run["cuda_peak_reserved_bytes"] <= 24696061952
research_promote = (
    label_safe
    and memory_pass
    and best_paired["official_top2_points"] > baseline_points
)
deployment_promote = research_promote and bool(best_paired["new_union_exact_tasks"])
summary = {
    "status": "complete",
    "label_safe": label_safe,
    "panel_is_unbiased": False,
    "panel_selection": "disjoint production-primary failures",
    "curve": curve,
    "paired_top1_curve": paired,
    "best_raw_step": best_raw_step,
    "best_paired_step": best_paired_step,
    "paired_top2_delta_over_step0": best_paired["official_top2_points"] - baseline_points,
    "new_production_union_exact_tasks": best_paired["new_union_exact_tasks"],
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "l4_memory_gate_pass": memory_pass,
    "research_promote": research_promote,
    "deployment_promote": deployment_promote,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
(root / "PROTOCOL_AUDIT.json").write_text(
    json.dumps(
        {
            "status": "pass" if label_safe else "fail",
            "plan_sha256": protocol["plan_sha256"],
            "challenge_sha256": protocol["challenges_sha256"],
            "solution_argument_supported": protocol["solution_file_argument_supported"],
            "query_labels_used_for_training": run["query_labels_used_for_training"],
            "test_outputs_used_for_training": protocol["test_outputs_used_for_training"],
            "test_outputs_used_for_generation": protocol["test_outputs_used_for_generation"],
            "scoring_ran_only_after_generation_complete": True,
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
