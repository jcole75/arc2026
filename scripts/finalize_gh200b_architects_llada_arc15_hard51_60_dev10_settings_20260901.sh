#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_arc15_hard51_60_dev10_settings_b2_gh200b_retry1_20260901
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-arc15-hard51-60-dev10-settings-b2-retry1-20260901
archive=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard51_60_dev10_settings_b2_gh200b_retry1_20260901
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo docker start '$container' >/dev/null 2>&1 || true"
}

cd "$repo"
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
say 'waiting for ARC-1.5 Hard dev10 settings screen'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    restore_vllm
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-arc15-dev10-finalize.XXXXXX)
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

for arm in zero_r2_a4_b2 zero_r4_a4_b2 zero_r4_a8_b2 zero_r8_a8_b2; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/grid/arms/$arm/submission_step_0.json" \
    --solutions "$solutions" \
    --plan "$work/run/grid/plans/$arm.json" \
    --output "$work/run/grid/arms/$arm/independent_score_step_0.json"
done
for step in 0 5 16; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/grid/arms/ttt16_r4_a8_b2/submission_step_${step}.json" \
    --solutions "$solutions" \
    --plan "$work/run/grid/plans/ttt16_r4_a8_b2.json" \
    --output "$work/run/grid/arms/ttt16_r4_a8_b2/independent_score_step_${step}.json"
done

python3 - "$work/run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
master = json.loads((root / "plan.json").read_text())
run = json.loads((root / "grid/run.json").read_text())
progress = json.loads((root / "grid/progress.json").read_text())
expected = [f"task_{value}" for value in range(51, 61)]
historical = {"task_11", "task_20", "task_21", "task_24", "task_34", "task_37", "task_40", "task_82", "task_87", "task_94"}
if historical & set(master["panel"]["task_ids"]):
    raise SystemExit("panel overlaps historical hard10")
if set(master["panel"]["task_ids"]) & {f"task_{value}" for value in range(1, 51)}:
    raise SystemExit("panel overlaps historical hard50")
if run["status"] != "complete" or progress["status"] != "complete":
    raise SystemExit("grid did not complete")
if run["task_ids"] != expected or run["query_count"] != 10 or len(run["arms"]) != 5:
    raise SystemExit("dev10 grid dimensions failed")
if run["solution_argument_supported"] is not False:
    raise SystemExit("live runner exposed a solution argument")
if run["test_outputs_used_for_training"] is not False or run["test_outputs_used_for_generation"] is not False:
    raise SystemExit("label-safety contract failed")

wall = {row["name"]: float(row["wall_seconds"]) for row in run["arms"]}
candidates = []
specs = [
    ("zero_r2_a4_b2", 0),
    ("zero_r4_a4_b2", 0),
    ("zero_r4_a8_b2", 0),
    ("zero_r8_a8_b2", 0),
    ("ttt16_r4_a8_b2", 0),
    ("ttt16_r4_a8_b2", 5),
    ("ttt16_r4_a8_b2", 16),
]
for arm, step in specs:
    arm_root = root / "grid/arms" / arm
    score = json.loads((arm_root / f"independent_score_step_{step}.json").read_text())
    child_run = json.loads((arm_root / "run.json").read_text())
    peak = int(child_run["cuda_peak_reserved_bytes"])
    if peak > int(master["selection"]["requires_cuda_reserved_bytes_at_most"]):
        raise SystemExit(f"L4 memory gate failed for {arm}")
    seconds = wall[arm]
    points = float(score["official_top2_points"])
    candidates.append(
        {
            "arm": arm,
            "step": step,
            "official_top1_points": score["official_top1_points"],
            "official_top2_points": score["official_top2_points"],
            "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
            "exact_top2_task_ids": score["exact_top2_task_ids"],
            "query_hits_top2": score["query_hits_top2"],
            "arm_wall_seconds": seconds,
            "official_top2_points_per_hour": points * 3600.0 / seconds if seconds else 0.0,
            "cuda_peak_reserved_bytes": peak,
        }
    )

def rank(row):
    return (
        float(row["official_top2_points"]),
        int(row["fully_solved_tasks_top2"]),
        int(row["query_hits_top2"]),
        float(row["official_top2_points_per_hour"]),
        -int(row["step"]),
        -float(row["arm_wall_seconds"]),
    )

winner = max(candidates, key=rank)
summary = {
    "status": "complete",
    "label_safe": True,
    "panel": "ARC-1.5 Hard task_51 through task_60 dev10",
    "panel_is_selection_dev": True,
    "confirmation_panel": "ARC-1.5 Hard task_61 through task_80",
    "candidates": candidates,
    "winner": winner,
    "selection_rule": master["selection"],
    "total_wall_seconds": run["wall_seconds"],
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
jq '{winner,total_wall_seconds,candidates}' "$archive/run/summary.json"
say "immutable ARC-1.5 Hard dev10 settings archive complete: $archive"
