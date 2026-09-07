#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
plan_local=${LLADA_CONFIRM_PLAN:?set LLADA_CONFIRM_PLAN to the frozen selected confirm20 plan}
remote_bundle=${LLADA_CONFIRM_REMOTE_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-arc15-hard61-80-confirm20-selected-20260901}
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo docker start '$container' >/dev/null 2>&1 || true"
}

cd "$repo"
[[ -s "$plan_local" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]
readarray -t identity < <(python3 - "$plan_local" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1]))
print(plan["run_id"])
print(int(plan["ttt"]["steps"]))
PY
)
run_id=${identity[0]}
step=${identity[1]}
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

say "waiting for frozen ARC-1.5 Hard confirm20: $run_id"
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    restore_vllm
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-arc15-confirm20-finalize.XXXXXX)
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
cp --reflink=auto "$0" scripts/score_architects_llada_holdout.py \
  scripts/prepare_architects_llada_arc15_confirm20.py "$work/source/"

python3 scripts/score_architects_llada_holdout.py \
  --submission "$work/run/run/submission_step_${step}.json" \
  --solutions "$solutions" \
  --plan "$work/run/plan.json" \
  --output "$work/run/independent_score.json"

python3 - "$work/run" "$plan_local" <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


root = Path(sys.argv[1])
local_plan_path = Path(sys.argv[2])
plan = json.loads((root / "plan.json").read_text())
local_plan = json.loads(local_plan_path.read_text())
run = json.loads((root / "run/run.json").read_text())
score = json.loads((root / "independent_score.json").read_text())
if plan != local_plan or sha(root / "plan.json") != sha(local_plan_path):
    raise SystemExit("remote confirm20 plan differs from frozen local plan")
expected = plan["panel"]["task_ids"]
allowed = [
    [f"task_{value}" for value in range(61, 81)],
    [f"task_{value}" for value in range(81, 101)],
]
if expected not in allowed:
    raise SystemExit("confirm20 task panel drift")
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 20:
    raise SystemExit("confirm20 dimensions failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("confirm20 label-safety contract failed")
if plan["panel"]["role"] not in {
    "untouched_confirmation_only",
    "second_untouched_confirmation_only",
}:
    raise SystemExit("confirmation role drift")
if plan["selection_provenance"]["confirmation_labels_may_not_change_policy"] is not True:
    raise SystemExit("confirmation policy-freeze drift")
if plan["promotion"]["confirmation_must_not_reselect_settings"] is not True:
    raise SystemExit("confirmation promotion drift")
peak = int(run["cuda_peak_reserved_bytes"])
if peak > int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]):
    raise SystemExit("confirm20 L4 memory gate failed")
wall = float(run["wall_seconds"])
points = float(score["official_top2_points"])
summary = {
    "status": "complete",
    "label_safe": True,
    "panel": (
        f"ARC-1.5 Hard {expected[0]} through {expected[-1]} "
        "untouched confirm20"
    ),
    "panel_role": "confirmation_only",
    "settings_frozen_from_dev": plan["selection_provenance"]["winner"],
    "confirmation_did_not_reselect_settings": True,
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
    "exact_top2_task_ids": score["exact_top2_task_ids"],
    "query_hits_top2": score["query_hits_top2"],
    "query_count": 20,
    "wall_seconds": wall,
    "official_top2_points_per_hour": points * 3600.0 / wall if wall else 0.0,
    "cuda_peak_reserved_bytes": peak,
    "dev_plan_sha256": plan["selection_provenance"]["dev_plan_sha256"],
    "dev_summary_sha256": plan["selection_provenance"]["dev_summary_sha256"],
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
jq . "$archive/run/summary.json"
say "immutable ARC-1.5 Hard confirm20 archive complete: $archive"
