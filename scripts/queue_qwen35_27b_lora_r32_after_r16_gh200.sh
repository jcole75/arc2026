#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${QWEN35_ROOT:-/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train}"
PREDECESSOR="${QWEN35_PREDECESSOR:-$ROOT/runs/arc2_train_plus_eval90_sft_lora_r16_u64_recovery_20260820}"
RUN="${QWEN35_RUN:-$ROOT/runs/arc2_train_plus_eval90_sft_lora_r32_u64_recovery_20260820}"
PY="$ROOT/venv/bin/python"
TRAIN="$ROOT/scripts/train_qwen35_arc_text_lora.py"
SUMMARIZE="$ROOT/scripts/summarize_qwen35_arc_text_lora.py"
COMPARE="$ROOT/scripts/compare_qwen35_arc_lora_runs.py"

mkdir -p "$RUN"
exec 9>"$RUN/queue.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/queue.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date -Is)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

if [[ -e "$RUN/COMPLETE" ]]; then
  echo "[$(date -Is)] already complete"
  exit 0
fi
rm -f "$RUN/FAILED"
printf '%s\n' "$(date -Is)" >"$RUN/QUEUED"

predecessor_pid="$(cat "$PREDECESSOR/run.pid")"
echo "[$(date -Is)] waiting for predecessor pid=$predecessor_pid"
while kill -0 "$predecessor_pid" 2>/dev/null; do
  cmdline="$(tr '\0' ' ' <"/proc/$predecessor_pid/cmdline" 2>/dev/null || true)"
  [[ "$cmdline" == *"$PREDECESSOR/adapter"* ]] || break
  sleep 30
done

PREDECESSOR_RUN_JSON="$PREDECESSOR/adapter/run.json"
PREDECESSOR_BASE_CACHE="$PREDECESSOR/adapter/base_eval.json"
base_eval_args=()
if [[ -s "$PREDECESSOR_RUN_JSON" ]]; then
  "$PY" "$SUMMARIZE" "$PREDECESSOR_RUN_JSON" \
    --output "$PREDECESSOR/adapter/score_report.json" \
    >"$PREDECESSOR/adapter/score_report.stdout.json"
  detail_level="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("base_eval_detail_level", "row_level"))' "$PREDECESSOR_RUN_JSON")"
  if [[ "$detail_level" == row_level ]]; then
    base_eval_args=(--base-eval-json "$PREDECESSOR_RUN_JSON")
  else
    base_eval_args=(--base-eval-summary-json "$PREDECESSOR_BASE_CACHE")
  fi
  echo "[$(date -Is)] predecessor complete; validated base cache will be reused"
elif [[ -s "$PREDECESSOR_BASE_CACHE" ]]; then
  detail_level="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("detail_level", ""))' "$PREDECESSOR_BASE_CACHE")"
  if [[ "$detail_level" == row_level ]]; then
    base_eval_args=(--base-eval-json "$PREDECESSOR_BASE_CACHE")
  else
    base_eval_args=(--base-eval-summary-json "$PREDECESSOR_BASE_CACHE")
  fi
  echo "[$(date -Is)] predecessor base checkpoint found; cached_base_detail=$detail_level"
else
  echo "[$(date -Is)] predecessor produced no run.json or base_eval.json; falling back to fresh base evaluation"
fi

while :; do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  [[ -z "$busy" ]] && break
  echo "[$(date -Is)] preserving existing GPU workload pid(s)=$busy"
  sleep 60
done

mkdir -p "$RUN/adapter"
printf '%s\n' "$(date -Is)" >"$RUN/STARTED"
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -n 1)"
  echo "run=$RUN"
  echo "predecessor=$PREDECESSOR"
  echo "experiment=matched rank ablation r32 alpha64"
  echo "training=max_updates=64 microbatch=1 accumulation=8 learning_rate=1e-5 train_views=8 seed=20260819 split_seed=20260819"
  echo "evaluation=max_new_tokens=2048 inference_batch_probe_max=2 holdout30_role=evaluation_only"
  echo "base_eval_args=${base_eval_args[*]}"
  echo "files_sha256:"
  sha256sum \
    "$0" "$TRAIN" "$SUMMARIZE" "$COMPARE" \
    "$ROOT/data/arc-agi-2_training_challenges.json" \
    "$ROOT/data/arc-agi-2_training_solutions.json" \
    "$ROOT/data/arc-agi-2_evaluation_challenges.json" \
    "$ROOT/data/arc-agi-2_evaluation_solutions.json" \
    "$ROOT/data/arc2_holdout30_task_ids.json" \
    /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/challenges.json \
    /lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/solutions.json \
    "$ROOT/models/Qwen3.5-27B/config.json" \
    "$ROOT/models/Qwen3.5-27B/model.safetensors.index.json"
  if [[ ${#base_eval_args[@]} -gt 0 ]]; then
    sha256sum "${base_eval_args[-1]}"
  fi
} >"$RUN/PROVENANCE_START.txt"
echo "[$(date -Is)] starting matched rank ablation r32 alpha64; cached_base=$([[ ${#base_eval_args[@]} -gt 0 ]] && echo yes || echo no)"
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
  --lora-r 32 \
  --lora-alpha 64 \
  --lora-dropout 0.05 \
  --log-every 10 \
  --eval-progress-every 1 \
  "${base_eval_args[@]}" \
  2>&1 | tee "$RUN/run.log"

test "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN/adapter/run.json")" = complete
"$PY" "$SUMMARIZE" "$RUN/adapter/run.json" \
  --output "$RUN/adapter/score_report.json" \
  >"$RUN/adapter/score_report.stdout.json"
if [[ -s "$PREDECESSOR_RUN_JSON" ]]; then
  "$PY" "$COMPARE" "$PREDECESSOR_RUN_JSON" "$RUN/adapter/run.json" \
    --output "$RUN/r16_vs_r32_paired.json" \
    >"$RUN/r16_vs_r32_paired.stdout.json"
fi
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "comparison=LoRA rank 32 alpha 64 versus predecessor rank 16 alpha 32; all other training settings matched"
  sha256sum "$TRAIN" "$SUMMARIZE" "$COMPARE"
  if [[ -s "$PREDECESSOR_RUN_JSON" ]]; then
    sha256sum "$PREDECESSOR_RUN_JSON"
  fi
} >"$RUN/PROVENANCE.txt"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] complete report=$RUN/adapter/score_report.json"
