#!/usr/bin/env bash
set -uo pipefail

cd /home/jcole75/arc2026

MODEL=/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16
RUN_ROOT=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/inputonly_decode_frontier3_v128
UPDATE_FRONTIER=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/batch_frontier5_u64_v4_r16/VERIFY_COMPLETE
ID_STOP_COMPLETE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/id_stop_frontier5_s64_v4_r16/VERIFY_COMPLETE
ID_STOP_SELECTION=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/id_stop_frontier5_s64_v4_r16/selection.json
TASKS=task_7,task_20,task_24
ADAPTATION_CACHE="${RUN_ROOT}/adaptation_cache"

mkdir -p "${RUN_ROOT}"
exec >> "${RUN_ROOT}/driver.log" 2>&1

while [[ ! -f "${UPDATE_FRONTIER}" ]]; do
  sleep 30
done
while [[ ! -f "${ID_STOP_COMPLETE}" ]]; do
  sleep 30
done
read -r prompt_learning_rate prompt_steps < <(
  .venv/bin/python3 -c '
import json, sys
selection = json.load(open(sys.argv[1]))
if selection.get("status") != "complete" or selection.get("best_factorized_id") is None:
    raise SystemExit("verified ID-stop selection is incomplete")
arm = selection["best_factorized_id"]
print(arm["prompt_learning_rate"], arm["prompt_steps"])
' "${ID_STOP_SELECTION}"
)
if [[ -z "${prompt_learning_rate}" || -z "${prompt_steps}" ]]; then
  echo "Verified ID-stop selection lacks prompt LR or step count" >&2
  exit 2
fi
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

run_arm() {
  local decode_batch=$1
  local output="${RUN_ROOT}/factorized_decode_b${decode_batch}"
  local cache_args
  if (( decode_batch == 1 )); then
    cache_args=(--write-adaptation-cache "${ADAPTATION_CACHE}")
  else
    cache_args=(--read-adaptation-cache "${ADAPTATION_CACHE}")
  fi
  if [[ -f "${output}/COMPLETE" || -f "${output}/FAILED" ]]; then
    echo "Skipping terminal decode batch ${decode_batch}"
    return 0
  fi
  echo "Starting input-only decode batch ${decode_batch} at $(date --iso-8601=seconds)"
  env \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    .venv/bin/python3 scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py \
      --model "${MODEL}" \
      --challenges data/arc-agi-1-5_eval_set_100_hard_challenges.json \
      --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json \
      --run-dir "${output}" \
      --task-ids "${TASKS}" \
      --mode factorized \
      --injection additive \
      --views 128 \
      --virtual-tokens 4 \
      --steps 64 \
      --train-examples 64 \
      --train-batch-size 1 \
      --decode-batch-size "${decode_batch}" \
      --prompt-learning-rate "${prompt_learning_rate}" \
      --prompt-steps "${prompt_steps}" \
      --lora-learning-rate 5e-5 \
      --lora-r 16 \
      --lora-alpha 16 \
      --max-new-tokens 256 \
      --seed 42 \
      --log-every 16 \
      "${cache_args[@]}"
  local status=$?
  if (( status != 0 )); then
    echo "Decode batch ${decode_batch} failed with status ${status}; continuing" >&2
  fi
}

for decode_batch in 1 8 32 64 128; do
  run_arm "${decode_batch}"
done

.venv/bin/python3 - "${RUN_ROOT}" <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
rows = []
baseline_hash = None
baseline_path = root / "factorized_decode_b1" / "submission.json"
if baseline_path.exists():
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
for arm in sorted(root.glob("factorized_decode_b*")):
    result_path = arm / "result.json"
    failed_path = arm / "FAILED"
    if not result_path.exists():
        rows.append({
            "arm": arm.name,
            "status": "failed" if failed_path.exists() else "incomplete",
            "failure": failed_path.read_text().strip() if failed_path.exists() else None,
        })
        continue
    result = json.loads(result_path.read_text())
    reports = result["task_reports"]
    submission_path = arm / "submission.json"
    submission_hash = hashlib.sha256(submission_path.read_bytes()).hexdigest()
    total_jobs = sum(report["requested_views"] for report in reports)
    decode_seconds = sum(report["decode_seconds"] for report in reports)
    rows.append({
        "arm": arm.name,
        "status": result["status"],
        "decode_batch_size": result["decode_batch_size"],
        "score": result["score"],
        "decode_jobs": total_jobs,
        "decode_seconds": decode_seconds,
        "decode_jobs_per_second": total_jobs / decode_seconds,
        "decode_peak_allocated_bytes": max(report["decode_peak_allocated_bytes"] for report in reports),
        "median_task_decode_seconds": statistics.median(report["decode_seconds"] for report in reports),
        "submission_sha256": submission_hash,
        "identical_to_batch1": submission_hash == baseline_hash,
        "adaptation_cache_sha256_by_task": {
            report["task_id"]: report["adaptation_cache_sha256"] for report in reports
        },
        "decode_tokens_sha256_by_task": {
            report["task_id"]: report["decode_tokens_sha256"] for report in reports
        },
    })
(root / "analysis.json").write_text(json.dumps({"baseline_sha256": baseline_hash, "arms": rows}, indent=2) + "\n")
PY

touch "${RUN_ROOT}/FRONTIER_COMPLETE"
if ! .venv/bin/python3 scripts/verify_nvarc_qwen2b_decode_frontier.py \
  --root "${RUN_ROOT}" \
  --id-stop-selection "${ID_STOP_SELECTION}" \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json; then
  echo "Decode frontier verification failed" >&2
  exit 2
fi
echo "Input-only decode frontier terminal at $(date --iso-8601=seconds)"
