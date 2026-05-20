#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/jcole75/arc2026"
PY="/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$ROOT/benchmark_results/t5gemma2_270m_lr_decay_dropout_$RUN_ID}"

LR_VALUES="${LR_VALUES:-1e-5 3e-5 5e-5 1e-4 2e-4}"
STEPS="${STEPS:-512}"
WARMUP_STEPS="${WARMUP_STEPS:-32}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-1024}"
EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
MAX_LENGTH="${MAX_LENGTH:-10240}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-700}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LR_SCHEDULER="${LR_SCHEDULER:-linear_decay}"
LR_MIN_RATIO="${LR_MIN_RATIO:-0.0}"
LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-64}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"

mkdir -p "$OUT"
cd "$ROOT" || exit 1

load_env_token() {
  if [[ -f "$ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT/.env"
    set +a
  fi
  export HF_TOKEN="${HUGGINGFACE_TOKEN:-${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
}

wait_for_gpu() {
  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "GPU compute was idle for two polls; starting T5Gemma2 270M sweep."
        return 0
      fi
      echo "GPU compute is idle; waiting one more poll before starting."
    else
      idle_count=0
      echo "Waiting for GPU compute to go idle; active PIDs: $compute"
    fi
    sleep "$GPU_POLL_SECONDS"
  done
}

run_cmd() {
  local name="$1"
  shift
  echo
  echo "=== $name ==="
  echo "Started: $(date --iso-8601=seconds)"
  "$@"
  local status=$?
  echo "Finished: $(date --iso-8601=seconds) status=$status"
  return 0
}

summarize() {
  OUT_FOR_SUMMARY="$OUT" "$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT_FOR_SUMMARY"])

def result_from(data):
    return data.get("result") or (data.get("results") or [{}])[0]

def shape(grid):
    if not isinstance(grid, list) or not grid:
        return None
    if not all(isinstance(row, list) for row in grid):
        return None
    widths = {len(row) for row in grid}
    if len(widths) != 1:
        return None
    return len(grid), next(iter(widths))

def pixel_metrics(predictions):
    matches = 0
    total = 0
    same_shape = 0
    row_errors = 0
    no_cache = 0
    for prediction in predictions or []:
        if prediction.get("error"):
            row_errors += 1
        if prediction.get("generation_use_cache") is False:
            no_cache += 1
        target = prediction.get("target_grid")
        output = prediction.get("predicted_grid")
        if not target:
            continue
        total += sum(len(row) for row in target)
        if output and shape(output) == shape(target):
            same_shape += 1
            for output_row, target_row in zip(output, target):
                matches += sum(1 for output_cell, target_cell in zip(output_row, target_row) if output_cell == target_cell)
    return matches, total, same_shape, row_errors, no_cache

rows = []
for path in sorted(out.glob("*.json")):
    data = json.loads(path.read_text())
    result = result_from(data)
    args = data.get("args") or data.get("settings") or {}
    if not result or not str(result.get("name", "")).startswith("t5gemma2_270m_lr"):
        continue
    matches, total, same_shape, row_errors, no_cache = pixel_metrics(result.get("eval_predictions") or [])
    lr = float(args.get("learning_rate") or 0.0)
    rows.append(
        {
            "artifact": path.name,
            "lr": lr,
            "status": result.get("status") or "",
            "train_used": result.get("train_rows_used") or 0,
            "train_loaded": result.get("train_rows_loaded") or 0,
            "eval_generated": result.get("eval_rows_generated") or 0,
            "eval_loaded": result.get("eval_rows_loaded") or 0,
            "parse": result.get("eval_parse_ok") or 0,
            "exact": result.get("eval_exact_grid_matches") or 0,
            "seconds_per_step": result.get("seconds_per_step"),
            "tokens_per_second": result.get("tokens_per_second"),
            "peak_memory_mb": result.get("peak_memory_mb"),
            "last10": result.get("mean_loss_last_10"),
            "final": result.get("final_loss"),
            "pixel_matches": matches,
            "pixel_total": total,
            "pixel_acc": matches / total if total else 0.0,
            "same_shape": same_shape,
            "row_errors": row_errors,
            "no_cache": no_cache,
            "lr_scheduler": args.get("lr_scheduler"),
            "lr_min_ratio": args.get("lr_min_ratio"),
            "lora_dropout": args.get("lora_dropout"),
        }
    )

success = [row for row in rows if row["status"] == "success"]
best = max(success, key=lambda row: (row["exact"], row["pixel_acc"], row["parse"], -(row["last10"] or 999.0))) if success else None

lines = [
    "# T5Gemma2 270M LR Decay + Dropout Sweep",
    "",
    "Model: `google/t5gemma-2-270m-270m`.",
    "",
    "Settings: same compact NVARC text LR grid shape as the T5Gemma 2B screen, with `linear_decay` LR schedule, `lr_min_ratio=0.0`, and nonzero LoRA dropout.",
    "",
    "| LR | Status | Train used | Eval generated | Parse OK | Exact grid | Strict pixel | Same shape | Row errors | No-cache rows | Step s | Tokens/s | VRAM MiB | Last10 loss | Final loss | Artifact |",
    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for row in sorted(rows, key=lambda item: item["lr"]):
    lines.append(
        "| "
        + " | ".join(
            [
                f"{row['lr']:.0e}",
                row["status"],
                f"{row['train_used']}/{row['train_loaded']}",
                f"{row['eval_generated']}/{row['eval_loaded']}",
                f"{row['parse']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['exact']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['pixel_matches']}/{row['pixel_total']} ({row['pixel_acc']:.2%})" if row["pixel_total"] else "n/a",
                f"{row['same_shape']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                str(row["row_errors"]),
                str(row["no_cache"]),
                f"{row['seconds_per_step']:.3f}" if row["seconds_per_step"] is not None else "",
                f"{row['tokens_per_second']:.1f}" if row["tokens_per_second"] is not None else "",
                f"{row['peak_memory_mb']:.0f}" if row["peak_memory_mb"] is not None else "",
                f"{row['last10']:.4f}" if row["last10"] is not None else "",
                f"{row['final']:.4f}" if row["final"] is not None else "",
                f"`{row['artifact']}`",
            ]
        )
        + " |"
    )
lines.append("")
if best:
    lines.append(f"Selected LR by exact, then strict pixel, then parse, then lower last-10 loss: `{best['lr']:.0e}`.")
else:
    lines.append("No successful rows completed.")
lines.append("")
summary = out / "summary.md"
summary.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {summary}")
PY
}

echo "Output: $OUT"
echo "LR values: $LR_VALUES"
echo "Scheduler: $LR_SCHEDULER min_ratio=$LR_MIN_RATIO"
echo "LoRA dropout: $LORA_DROPOUT"
load_env_token
wait_for_gpu

for lr in $LR_VALUES; do
  lr_label="${lr//./p}"
  lr_label="${lr_label//-/m}"
  run_cmd "t5gemma2_270m_lr_$lr" "$PY" scripts/train_eval_seq2seq_text_lora.py \
    --output-dir "$OUT" \
    --train-sample-count "$TRAIN_SAMPLES" \
    --eval-sample-count "$EVAL_SAMPLES" \
    --max-length "$MAX_LENGTH" \
    --max-target-length "$MAX_TARGET_LENGTH" \
    --steps "$STEPS" \
    --warmup-steps "$WARMUP_STEPS" \
    --batch-size 1 \
    --gradient-accumulation-steps 2 \
    --learning-rate "$lr" \
    --lr-scheduler "$LR_SCHEDULER" \
    --lr-min-ratio "$LR_MIN_RATIO" \
    --lora-dropout "$LORA_DROPOUT" \
    --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
    --eval-max-input-length "$MAX_LENGTH" \
    --eval-use-cache \
    --eval-no-cache-input-length-over 4096 \
    --eval-retry-no-cache-on-error \
    --eval-temperature 0.0 \
    --eval-top-p 1.0 \
    --eval-report-count 6 \
    --log-every-steps "$LOG_EVERY_STEPS" \
    --attn-implementation sdpa \
    --trust-remote-code \
    --allow-remote-model-files \
    --name "t5gemma2_270m_lr${lr_label}_linear_decay_dropout" \
    --model-path google/t5gemma-2-270m-270m
done

summarize
echo "T5Gemma2 270M LR decay/dropout sweep finished: $(date --iso-8601=seconds)"
