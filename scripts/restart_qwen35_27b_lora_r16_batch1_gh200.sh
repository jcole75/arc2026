#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${QWEN35_ROOT:-/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train}"
RUN="${QWEN35_RUN:-$ROOT/runs/arc2_train_plus_eval90_sft_lora_r16_u64_recovery_20260820}"
BASE_SUMMARY="${QWEN35_BASE_SUMMARY:-$ROOT/runs/arc2_train_plus_eval90_sft_lora_r16_batch1_recovery_20260820/base_eval_recovered.json}"
PY="$ROOT/venv/bin/python"
TRAIN="$ROOT/scripts/train_qwen35_arc_text_lora.py"
SUMMARIZE="$ROOT/scripts/summarize_qwen35_arc_text_lora.py"

mkdir -p "$RUN/adapter"
exec 9>"$RUN/run.lock"
flock -n 9 || exit 0
trap 'status=$?; printf "%s exit_status=%s\n" "$(date -Is)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

if [[ -e "$RUN/COMPLETE" ]]; then
  echo "[$(date -Is)] already complete"
  exit 0
fi
test -s "$BASE_SUMMARY"
rm -f "$RUN/FAILED"
printf '%s\n' "$(date -Is)" >"$RUN/STARTED"

while :; do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  [[ -z "$busy" ]] && break
  echo "[$(date -Is)] preserving existing GPU workload pid(s)=$busy" >>"$RUN/run.log"
  sleep 30
done

echo "[$(date -Is)] starting r16 recovery with measured-safe microbatch=1" >>"$RUN/run.log"
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -n 1)"
  echo "run=$RUN"
  echo "experiment=r16 alpha32 bounded recovery"
  echo "training=max_updates=64 microbatch=1 accumulation=8 learning_rate=1e-5 train_views=8 seed=20260819 split_seed=20260819"
  echo "evaluation=max_new_tokens=2048 inference_batch_probe_max=2 holdout30_role=evaluation_only"
  echo "files_sha256:"
  sha256sum \
    "$0" "$TRAIN" "$SUMMARIZE" "$BASE_SUMMARY" \
    "$ROOT/data/arc-agi-2_training_challenges.json" \
    "$ROOT/data/arc-agi-2_training_solutions.json" \
    "$ROOT/data/arc-agi-2_evaluation_challenges.json" \
    "$ROOT/data/arc-agi-2_evaluation_solutions.json" \
    "$ROOT/data/arc2_holdout30_task_ids.json" \
    /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/challenges.json \
    /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/solutions.json \
    "$ROOT/models/Qwen3.5-27B/config.json" \
    "$ROOT/models/Qwen3.5-27B/model.safetensors.index.json"
} >"$RUN/PROVENANCE_START.txt"
"$PY" -u "$TRAIN" \
  --model-path "$ROOT/models/Qwen3.5-27B" \
  --challenges "$ROOT/data/arc-agi-2_training_challenges.json" \
  --solutions "$ROOT/data/arc-agi-2_training_solutions.json" \
  --additional-train-challenges "$ROOT/data/arc-agi-2_evaluation_challenges.json" \
  --additional-train-solutions "$ROOT/data/arc-agi-2_evaluation_solutions.json" \
  --exclude-additional-train-task-ids "$ROOT/data/arc2_holdout30_task_ids.json" \
  --holdout-challenges /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/challenges.json \
  --holdout-solutions /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/solutions.json \
  --output-dir "$RUN/adapter" \
  --seed 20260819 \
  --split-seed 20260819 \
  --eval-fraction 0.15 \
  --train-views 8 \
  --max-length 8192 \
  --max-new-tokens 2048 \
  --inference-probe-new-tokens 128 \
  --batch-size 1 \
  --max-train-batch-size 1 \
  --max-inference-batch-size 2 \
  --batch-memory-fraction 0.98 \
  --gradient-accumulation-steps 8 \
  --epochs 1 \
  --max-train-updates 64 \
  --learning-rate 1e-5 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --log-every 10 \
  --eval-progress-every 1 \
  --base-eval-summary-json "$BASE_SUMMARY" \
  >>"$RUN/run.log" 2>&1 &
train_pid=$!
printf '%s\n' "$train_pid" >"$RUN/run.pid"
wait "$train_pid"

test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN/adapter/run.json")" = complete
"$PY" "$SUMMARIZE" "$RUN/adapter/run.json" \
  --output "$RUN/adapter/score_report.json" \
  >"$RUN/adapter/score_report.stdout.json"
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "recovery=aggregate frozen baseline recovered from predecessor log after conservative headroom rejection"
  echo "training_batch=1 measured end-to-end on GH200; acceptance threshold=0.98"
  echo "training_budget=64 optimizer updates; gradient_accumulation=8; selected from measured runtime to finish evaluation within the monitoring window"
  sha256sum "$TRAIN" "$SUMMARIZE" "$BASE_SUMMARY"
} >"$RUN/PROVENANCE.txt"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] complete report=$RUN/adapter/score_report.json" >>"$RUN/run.log"
