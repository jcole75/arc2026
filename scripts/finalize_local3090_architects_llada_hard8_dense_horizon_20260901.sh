#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_id=architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
root=$repo/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
production=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k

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

work=$(mktemp -d /tmp/architects-llada-dense-horizon-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/source"
rsync -a --checksum "$root/" "$work/run/"
for source in \
  scripts/launch_local3090_architects_llada_hard8_dense_horizon_20260901.sh \
  scripts/finalize_local3090_architects_llada_hard8_dense_horizon_20260901.sh \
  scripts/run_architects_llada_ttt_curve.py \
  scripts/score_architects_llada_holdout.py \
  scripts/analyze_llada_deployable_two_attempt_merges.py \
  docs/experiments/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_plan_20260901.json; do
  cp --reflink=auto "$source" "$work/source/"
done
sha256sum "$solutions" >"$work/SCORING_SOLUTIONS_SOURCE_SHA256"

for step in 0 16 24 32 48 64; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" \
    --solutions "$solutions" --plan "$work/run/plan.json" \
    --output "$work/run/independent_score_step_${step}.json"
done
python3 scripts/analyze_llada_deployable_two_attempt_merges.py \
  --llada-run "$work/run" --production-root "$production" \
  --solutions "$solutions" --plan "$work/run/plan.json" \
  --output-dir "$work/run/fixed_two_attempt_merges"

python3 - "$work/run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
protocol = json.loads((root / "protocol.json").read_text())
merges = json.loads(
    (root / "fixed_two_attempt_merges/two_attempt_merge_report.json").read_text()
)
policy = "production_1_llada_1"
baseline_exact = set(merges["production_top2_baseline"]["exact_top2_task_ids"])
required = {"3dc255db", "c7f57c3e"}
curve = {}
eligible = []
for step in (0, 16, 24, 32, 48, 64):
    scored = merges["checkpoints"][str(step)]["policies"][policy]
    new_exact = sorted(set(scored["exact_top2_task_ids"]) - baseline_exact)
    row = {
        "official_top2_points": scored["official_top2_points"],
        "net_official_delta_vs_production_top2": scored[
            "net_official_delta_vs_production_top2"
        ],
        "new_exact_task_ids": new_exact,
        "gained_query_keys": scored["gained_query_keys_vs_production_top2"],
        "lost_query_keys": scored["lost_query_keys_vs_production_top2"],
    }
    curve[str(step)] = row
    if required.issubset(new_exact) and not row["lost_query_keys"]:
        eligible.append(step)
label_safe = (
    run["query_labels_used_for_training"] is False
    and protocol["solution_file_argument_supported"] is False
    and protocol["test_outputs_used_for_training"] is False
    and protocol["test_outputs_used_for_generation"] is False
)
summary = {
    "status": "complete",
    "panel_is_unbiased": False,
    "label_safe": label_safe,
    "fixed_policy": policy,
    "curve": curve,
    "earliest_checkpoint_retaining_both_step64_exact_gains": min(eligible)
    if eligible
    else None,
    "run_wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "l4_memory_gate_pass": run["cuda_peak_reserved_bytes"] <= 24696061952,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
if not label_safe:
    raise SystemExit("dense-horizon label-safety audit failed")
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
