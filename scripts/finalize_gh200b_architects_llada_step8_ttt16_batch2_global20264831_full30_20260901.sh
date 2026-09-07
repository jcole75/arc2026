#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
run_id=architects_llada_step8_ttt16_batch2_global20264831_full30_gh200b_20260901
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
remote_bundle=${LLADA_BUNDLE:?set LLADA_BUNDLE}
plan=$repo/docs/experiments/architects_llada_step8_ttt16_batch2_global20264831_full30_plan_20260901.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
archive=/media/jcole75/8T/arc2026-runs/$run_id

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == jcole75 ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

say "waiting for terminal full30 LLaDA TTT16 gate: $run_id"
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-full30-ttt16-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle" "$work/source"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cp --reflink=auto "$0" scripts/score_architects_llada_holdout.py "$work/source/"

for step in 0 16; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/run/submission_step_${step}.json" \
    --solutions "$solutions" \
    --plan "$work/run/plan.json" \
    --output "$work/run/independent_score_step_${step}.json"
done

python3 - "$work/run" "$plan" <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


root = Path(sys.argv[1])
local_plan_path = Path(sys.argv[2])
plan = json.loads((root / "plan.json").read_text())
local_plan = json.loads(local_plan_path.read_text())
run = json.loads((root / "run/run.json").read_text())
scores = {
    step: json.loads((root / f"independent_score_step_{step}.json").read_text())
    for step in (0, 16)
}
if plan != local_plan or sha(root / "plan.json") != sha(local_plan_path):
    raise SystemExit("remote plan differs from frozen local plan")
expected = plan["panel"]["task_ids"]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 50:
    raise SystemExit("full30 dimensions failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("label-safety contract failed")
if run["ttt_steps"] != 16 or run["checkpoints"] != [0, 16]:
    raise SystemExit("checkpoint contract failed")
peak = int(run["cuda_peak_reserved_bytes"])
if peak > int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]):
    raise SystemExit("L4 memory gate failed")

inference_seconds = {0: 0.0, 16: 0.0}
training_seconds = 0.0
invalid_outputs = {0: 0, 16: 0}
for report in run["task_reports"]:
    training_seconds += sum(float(row["wall_seconds"]) for row in report["training"])
    for checkpoint in report["checkpoints"]:
        step = int(checkpoint["step"])
        inference_seconds[step] += float(checkpoint["wall_seconds"])
        for query in checkpoint["inference"]["queries"]:
            for batch in query["batches"]:
                invalid_outputs[step] += sum(int(value) for value in batch["invalid_output_token_counts"])

zero_ids = set(scores[0]["exact_top2_task_ids"])
ttt_ids = set(scores[16]["exact_top2_task_ids"])
summary = {
    "status": "complete",
    "label_safe": True,
    "panel_role": plan["panel"]["role"],
    "unbiased_holdout_estimate": False,
    "tasks": 30,
    "queries": 50,
    "wall_seconds": float(run["wall_seconds"]),
    "training_seconds": training_seconds,
    "inference_seconds": {str(k): v for k, v in inference_seconds.items()},
    "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
    "cuda_peak_reserved_bytes": peak,
    "invalid_output_token_counts": {str(k): v for k, v in invalid_outputs.items()},
    "step0": {
        "official_top1_points": scores[0]["official_top1_points"],
        "official_top2_points": scores[0]["official_top2_points"],
        "fully_solved_tasks_top2": scores[0]["fully_solved_tasks_top2"],
        "query_hits_top2": scores[0]["query_hits_top2"],
        "exact_top2_task_ids": scores[0]["exact_top2_task_ids"],
    },
    "step16": {
        "official_top1_points": scores[16]["official_top1_points"],
        "official_top2_points": scores[16]["official_top2_points"],
        "fully_solved_tasks_top2": scores[16]["fully_solved_tasks_top2"],
        "query_hits_top2": scores[16]["query_hits_top2"],
        "exact_top2_task_ids": scores[16]["exact_top2_task_ids"],
    },
    "step16_additive_vs_step0": sorted(ttt_ids - zero_ids),
    "step16_losses_vs_step0": sorted(zero_ids - ttt_ids),
    "step0_step16_union_exact_tasks": sorted(zero_ids | ttt_ids),
    "selection_provenance": plan["selection_provenance"],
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
jq . "$archive/run/summary.json"
say "immutable full30 LLaDA TTT16 archive complete: $archive"
