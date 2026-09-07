#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_nvarc_v2_step16_ttt_easy4_local3090_20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_easy4_local3090_20260831
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k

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

work=$(mktemp -d /tmp/architects-llada-step16-ttt-local3090-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run"
rsync -a --checksum "$root/" "$work/run/"
cp --reflink=auto scripts/launch_local3090_architects_llada_nvarc_v2_step16_ttt_easy4_20260831.sh "$work/"
cp --reflink=auto scripts/finalize_local3090_architects_llada_nvarc_v2_step16_ttt_easy4_20260831.sh "$work/"
cp --reflink=auto docs/experiments/architects_llada_nvarc_v2_step16_ttt_local3090_easy4_plan_20260831.json "$work/"

for step in 0 16; do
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
run = json.loads((root / "run.json").read_text())
curve = {}
for step in (0, 16):
    score = json.loads((root / f"independent_score_step_{step}.json").read_text())
    union = json.loads((root / f"production_union_step_{step}.json").read_text())
    if score["official_top2_points"] != union["llada_top2_points"]:
        raise SystemExit(f"independent score mismatch at step {step}")
    curve[str(step)] = {
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "exact_top2_task_ids": score["exact_top2_task_ids"],
        "query_hits_top2": score["query_hits_top2"],
        "production_union_points": union["candidate_bank_union_points"],
        "production_union_delta": union["official_union_delta"],
        "new_union_exact_tasks": union["new_union_exact_tasks"],
    }
retained = {"53fb4810", "7666fa5d"}.issubset(curve["16"]["exact_top2_task_ids"])
new_credit = bool({"78332cb0", "8f215267"} & set(curve["16"]["exact_top2_task_ids"]))
summary = {
    "status": "complete",
    "label_safe": True,
    "curve": curve,
    "top2_delta_over_step0": curve["16"]["official_top2_points"] - curve["0"]["official_top2_points"],
    "retained_step0_target_tasks": retained,
    "new_target_exact_task": new_credit,
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "promote": retained and new_credit and run["cuda_peak_reserved_bytes"] <= 24696061952,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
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
