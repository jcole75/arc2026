#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_seed20260901_step8_ttt16_global20264831_full30_gh200b_20260901
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-step8-ttt16-global20264831-full30-20260901
archive=/media/jcole75/8T/arc2026-runs/architects_llada_seed20260901_step8_ttt16_global20264831_full30_gh200b_20260901
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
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
say 'waiting for global-fixed full30 TTT16 run'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    restore_vllm
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-step8-ttt16-global-full30-finalize.XXXXXX)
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

for step in 0 5 16; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/run/submission_step_${step}.json" \
    --solutions "$solutions" \
    --plan "$work/run/plan.json" \
    --output "$work/run/run/independent_score_step_${step}.json"
done

python3 - "$work/run" "$solutions" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
solutions = json.loads(Path(sys.argv[2]).read_text())
run = json.loads((root / "run/run.json").read_text())
protocol = json.loads((root / "run/protocol.json").read_text())
plan = json.loads((root / "plan.json").read_text())
reports = json.loads((root / "run/task_reports.json").read_text())
expected = plan["panel"]["task_ids"]
if run["status"] != "complete" or run["task_ids"] != expected:
    raise SystemExit("run/panel contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("query labels were exposed to training")
if protocol["test_outputs_used_for_training"] is not False or protocol["test_outputs_used_for_generation"] is not False:
    raise SystemExit("test outputs were exposed")
if protocol.get("seed_scope") != "global_fixed_v1":
    raise SystemExit("seed-scope contract failed")
if run["checkpoints"] != [0, 5, 16] or run["ttt_steps"] != 16:
    raise SystemExit("checkpoint contract failed")
if run["task_reports"] != reports or [row["task_id"] for row in reports] != expected:
    raise SystemExit("task-report contract failed")
if len(reports) != 30 or run["query_count"] != 50:
    raise SystemExit("panel dimensions failed")
training = [row for task in reports for row in task["training"]]
if len(training) != 480 or not all(math.isfinite(float(row["loss"])) for row in training):
    raise SystemExit("training metrics failed")
if int(run["cuda_peak_reserved_bytes"]) > int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]):
    raise SystemExit("L4-memory gate failed")

submissions = {
    step: json.loads((root / f"run/submission_step_{step}.json").read_text())
    for step in (0, 5, 16)
}
scores = {
    step: json.loads((root / f"run/independent_score_step_{step}.json").read_text())
    for step in (0, 5, 16)
}
base = scores[0]
if base["official_top2_points"] != 2.0 or set(base["exact_top2_task_ids"]) != {"53fb4810", "7666fa5d"}:
    raise SystemExit("step-0 global-fixed reproduction failed")

def hit_keys(submission):
    return {
        f"{task_id}_{index}"
        for task_id in expected
        for index, (row, target) in enumerate(zip(submission[task_id], solutions[task_id], strict=True))
        if target in (row["attempt_1"], row["attempt_2"])
    }

base_hits = hit_keys(submissions[0])
rows = {}
for step in (0, 5, 16):
    hits = hit_keys(submissions[step])
    rows[str(step)] = {
        "official_top1_points": scores[step]["official_top1_points"],
        "official_top2_points": scores[step]["official_top2_points"],
        "exact_top2_task_ids": scores[step]["exact_top2_task_ids"],
        "query_hits_top2": scores[step]["query_hits_top2"],
        "gained_query_keys_vs_step0": sorted(hits - base_hits),
        "lost_query_keys_vs_step0": sorted(base_hits - hits),
    }
eligible = [
    step for step in (5, 16)
    if not rows[str(step)]["lost_query_keys_vs_step0"]
    and rows[str(step)]["official_top2_points"] > rows["0"]["official_top2_points"]
]
winner = max(eligible, key=lambda step: (rows[str(step)]["official_top2_points"], -step), default=None)
summary = {
    "status": "complete",
    "label_safe": True,
    "panel_is_unbiased": False,
    "tasks": 30,
    "queries": 50,
    "curve": rows,
    "winner_step": winner,
    "promotion_approved": winner is not None,
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_allocated_bytes": run["cuda_peak_allocated_bytes"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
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
jq '{curve,winner_step,promotion_approved,wall_seconds,cuda_peak_reserved_bytes}' "$archive/run/summary.json"
say "immutable global-fixed full30 TTT16 archive complete: $archive"
