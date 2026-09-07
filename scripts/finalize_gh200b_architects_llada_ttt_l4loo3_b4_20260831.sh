#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_ttt_l4loo3_r4_b4_gh200b_20260831
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-ttt-l4loo3-b4-20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_ttt_l4loo3_r4_b4_gh200b_20260831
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
say 'waiting for the original-style LLaDA L4 leave-one-out three-task batch-4 TTT gate'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-ttt-l4mem3-b4-finalize.XXXXXX)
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
cp --reflink=auto scripts/finalize_gh200b_architects_llada_ttt_l4loo3_b4_20260831.sh "$work/"

for step in 0 16 128; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
  python3 scripts/analyze_llada_against_production.py \
    --llada-submission "$work/run/submission_step_${step}.json" --production-root "$primary" \
    --solutions "$solutions" --plan "$work/run/plan.json" \
    --output "$work/run/production_union_step_${step}.json"
done

python3 - "$work/run" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
if run["status"] != "complete" or run["query_labels_used_for_training"] is not False:
    raise SystemExit("LLaDA TTT run is not clean")
if run["task_ids"] != ["7666fa5d", "78332cb0", "8f215267"] or run["query_count"] != 4:
    raise SystemExit("LLaDA TTT L4 leave-one-out panel mismatch")
if run.get("training_pairs_per_step") != 2 or run.get("activation_checkpointing") != "whole_layer":
    raise SystemExit("LLaDA pairwise LOO/checkpointing receipt mismatch")
curve = {}
for step in (0, 16, 128):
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
winner = max(
    (0, 16, 128),
    key=lambda step: (
        curve[str(step)]["official_top2_points"],
        curve[str(step)]["official_top1_points"],
        -step,
    ),
)
baseline = curve["0"]["official_top2_points"]
limit = 24_696_061_952
peak_reserved = int(run["cuda_peak_reserved_bytes"])
step128 = json.loads((root / "independent_score_step_128.json").read_text())
step128_tasks = {row["task_id"]: row for row in step128["tasks"]}
quality_retained = (
    {"7666fa5d", "8f215267"}.issubset(step128["exact_top2_task_ids"])
    and step128_tasks["78332cb0"]["top2_points"] > 0
)
summary = {
    "status": "complete",
    "label_safe": True,
    "curve": curve,
    "winner_step": winner,
    "winner_top2_points": curve[str(winner)]["official_top2_points"],
    "winner_top1_points": curve[str(winner)]["official_top1_points"],
    "top2_delta_over_step0": curve[str(winner)]["official_top2_points"] - baseline,
    "wall_seconds": run["wall_seconds"],
    "trainable_parameters": run["trainable_parameters"],
    "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
    "cuda_peak_reserved_bytes": peak_reserved,
    "l4_reserved_memory_limit_bytes": limit,
    "l4_memory_gate_pass": peak_reserved <= limit,
    "quality_retained": quality_retained,
    "promote": peak_reserved <= limit and quality_retained,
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
say "immutable LLaDA L4 leave-one-out three-task batch-4 TTT gate archive complete: $archive"
