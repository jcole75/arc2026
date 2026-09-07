#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${ROOT}/repo_task_rng"
CHECKPOINT="${ROOT}/checkpoints/model.epoch400.pt"
CHALLENGES="${ROOT}/data/holdout30_challenges.json"
SOLUTIONS="${ROOT}/data/holdout30_solutions.json"
PROBE="${ROOT}/task_rng_replay_probe_epoch400"
TASK=arc2_holdout30::221dfab4
PYTHON=/home/jcole75/arc2026/.venv/bin/python3
UPSTREAM_UNIT=arc-mdlarc-epoch400-full30-ttt1000-airv128-20260903.service

mkdir -p "${PROBE}"
exec >> "${PROBE}/driver.log" 2>&1

while systemctl --user is-active --quiet "${UPSTREAM_UNIT}"; do
  sleep 30
done
if [[ ! -f "${ROOT}/runs/epoch400_holdout30_ttt1000_airv128/VERIFY_COMPLETE" ]]; then
  echo "Refusing replay probe: upstream full30 run is not verified" >&2
  exit 2
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 15
done

export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for replica in 1 2; do
  run="${PROBE}/replica${replica}"
  if [[ -f "${run}/COMPLETE" ]]; then
    continue
  fi
  "${PYTHON}" "${REPO}/ttt_airv.py" \
    --checkpoint "${CHECKPOINT}" \
    --challenges "${CHALLENGES}" \
    --solutions "${SOLUTIONS}" \
    --run-dir "${run}" \
    --task-ids "${TASK}" \
    --ttt-steps 1000 \
    --ttt-batch-size 32 \
    --ttt-max-augments 300 \
    --ttt-normuon-lr 0.0001 \
    --ttt-adamw-lr 0.0001 \
    --ttt-ema-rate 0.999 \
    --airv-views 128 \
    --eval-batch-size 32 \
    --seed 42
done

PYTHONPATH=/home/jcole75/arc2026/scripts \
PROBE="${PROBE}" TASK="${TASK}" REPO="${REPO}" "${PYTHON}" - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from verify_mdlarc_long_private_eval import score_submission


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


root = Path(os.environ["PROBE"])
task_id = os.environ["TASK"]
runs = [root / "replica1", root / "replica2"]
results = [load(run / "result.json") for run in runs]
submissions = [load(run / "submission.json") for run in runs]
# mdlARC result receipts do not expose the solution path, so use the immutable
# experiment sibling only after both predictions are finalized.
solutions_path = root.parent / "data" / "holdout30_solutions.json"
challenges_path = root.parent / "data" / "holdout30_challenges.json"
checkpoint_path = root.parent / "checkpoints" / "model.epoch400.pt"
solutions = load(solutions_path)
for index, (run, result, submission) in enumerate(zip(runs, results, submissions, strict=True), 1):
    if (
        result.get("status") != "complete"
        or not (run / "COMPLETE").is_file()
        or (run / "FAILED").exists()
    ):
        raise ValueError(f"replica {index} incomplete")
    if (
        result.get("task_rng_base_seed") != 42
        or result.get("task_rng_scope")
        != "reset torch and CUDA RNG to base seed plus sorted task index before each task"
        or result.get("task_receipts", [{}])[0].get("task_seed") != 42
    ):
        raise ValueError(f"replica {index} lacks the task-local seed receipt")
    if (
        result.get("checkpoint_sha256") != digest(checkpoint_path)
        or result.get("challenges_sha256") != digest(challenges_path)
        or int(result.get("ttt_steps_per_task", -1)) != 1000
        or int(result.get("airv_views", -1)) != 128
        or int(result.get("eval_batch_size", -1)) != 32
        or int(result.get("new_task_count", -1)) != 30
    ):
        raise ValueError(f"replica {index} recipe or input receipt drift")
    if set(submission) != {task_id}:
        raise ValueError(f"replica {index} task drift")

scores = [score_submission(submission, {task_id: solutions[task_id]}) for submission in submissions]
report = {
    "status": "verified_complete",
    "purpose": "measure byte/canonical replay stability after task-scoped torch/CUDA RNG reset",
    "task_id": task_id,
    "task_seed": 42,
    "evaluator_sha256": digest(Path(os.environ["REPO"]) / "ttt_airv.py"),
    "checkpoint_sha256": digest(checkpoint_path),
    "challenges_sha256": digest(challenges_path),
    "solutions_sha256": digest(solutions_path),
    "replicas": [
        {
            "run": str(run),
            "result_sha256": digest(run / "result.json"),
            "submission_sha256": digest(run / "submission.json"),
            "score": score,
        }
        for run, score in zip(runs, scores, strict=True)
    ],
    "submission_byte_identical": digest(runs[0] / "submission.json") == digest(runs[1] / "submission.json"),
    "submission_canonical_identical": submissions[0] == submissions[1],
    "score_identical": scores[0] == scores[1],
}
temporary = root / "verification.json.tmp"
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(root / "verification.json")
(root / "VERIFY_COMPLETE").touch()
print(json.dumps(report, indent=2, sort_keys=True))
PY

echo "Task-RNG replay probe complete at $(date --iso-8601=seconds)"
