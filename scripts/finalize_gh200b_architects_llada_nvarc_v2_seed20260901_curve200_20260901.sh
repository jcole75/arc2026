#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-nvarc-v2-seed20260901-curve200-20260901
archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901
seed1=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_continue200_confirm15_gh200b_retry2_20260831
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo docker start '$container' >/dev/null 2>&1 || true"
}

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
say 'waiting for rebuilt-NVARC-v2 LLaDA continuation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-nvarc-v2-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cp --reflink=auto scripts/finalize_gh200b_architects_llada_nvarc_v2_seed20260901_curve200_20260901.sh "$work/"

for step in 0 8 16 24 32 64 200; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
  python3 scripts/analyze_llada_against_production.py \
    --llada-submission "$work/run/submission_step_${step}.json" --production-root "$primary" \
    --solutions "$solutions" --plan "$work/run/plan.json" \
    --output "$work/run/production_union_step_${step}.json"
done

python3 - "$work/run" "$seed1/run/independent_score_step_16.json" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
seed1 = json.loads(Path(sys.argv[2]).read_text())
run = json.loads((root / "run.json").read_text())
if run["status"] != "complete" or run["query_labels_used_for_training"] is not False:
    raise SystemExit("continuation run is not clean")
steps = (0, 8, 16, 24, 32, 64, 200)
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
winner = max(steps, key=lambda step: (curve[str(step)]["official_top2_points"], curve[str(step)]["official_top1_points"], -step))
baseline = curve["0"]["official_top2_points"]
winner_curve = curve[str(winner)]
seed1_exact = set(seed1["exact_top2_task_ids"])
winner_exact = set(winner_curve["exact_top2_task_ids"])
new_exact_vs_seed1 = sorted(winner_exact - seed1_exact)
promote = (
    winner_curve["official_top2_points"] > seed1["official_top2_points"]
    or (
        winner_curve["official_top2_points"] == seed1["official_top2_points"]
        and bool(new_exact_vs_seed1)
    )
)
summary = {
    "status": "complete",
    "label_safe": True,
    "dataset_manifest_sha256": "041a924d5b04a8dc7b7467fb9b9555b21a848f6cdcaf2e4b0d3c258ebc9f3885",
    "curve": curve,
    "winner_step": winner,
    "winner_top1_points": winner_curve["official_top1_points"],
    "winner_top2_points": winner_curve["official_top2_points"],
    "top2_delta_over_step0": winner_curve["official_top2_points"] - baseline,
    "production_union_delta": winner_curve["production_union_delta"],
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_allocated_bytes": run["cuda_peak_allocated_bytes"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "seed20260831_step16_top2_points": seed1["official_top2_points"],
    "seed20260831_step16_exact_top2_task_ids": sorted(seed1_exact),
    "new_exact_top2_task_ids_vs_seed20260831": new_exact_vs_seed1,
    "promote_to_disjoint_hard8_confirmation": promote,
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
restore_vllm
say "immutable rebuilt-NVARC-v2 LLaDA continuation archive complete: $archive"
