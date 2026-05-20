#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/jcole75/arc2026"
PY="/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$ROOT/benchmark_results/qwen35_t5gemma_5000_$RUN_ID}"
LR_OUT="$OUT/t5gemma2b_lr_grid"
LONG_OUT="$OUT/long_5000"

LR_STEPS="${LR_STEPS:-512}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-32}"
LR_TRAIN_SAMPLES="${LR_TRAIN_SAMPLES:-1024}"
LR_EVAL_SAMPLES="${LR_EVAL_SAMPLES:-16}"
LR_VALUES="${LR_VALUES:-1e-5 3e-5 5e-5 1e-4 2e-4}"

LONG_STEPS="${LONG_STEPS:-5000}"
LONG_WARMUP_STEPS="${LONG_WARMUP_STEPS:-200}"
LONG_TRAIN_SAMPLES="${LONG_TRAIN_SAMPLES:-5000}"
LONG_EVAL_SAMPLES="${LONG_EVAL_SAMPLES:-32}"

MAX_LENGTH="${MAX_LENGTH:-10240}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-700}"
LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-250}"
WAIT_FOR_GPU_FREE="${WAIT_FOR_GPU_FREE:-1}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
WAIT_FOR_HF_TOKEN="${WAIT_FOR_HF_TOKEN:-1}"
HF_TOKEN_POLL_SECONDS="${HF_TOKEN_POLL_SECONDS:-300}"
QWEN35_LR="${QWEN35_LR:-5e-5}"
T5GEMMA2_1B_EVAL_MAX_INPUT_LENGTH="${T5GEMMA2_1B_EVAL_MAX_INPUT_LENGTH:-4096}"

mkdir -p "$LR_OUT" "$LONG_OUT"
cd "$ROOT" || exit 1

load_env_token() {
  if [[ -f "$ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT/.env"
    set +a
  fi
}

validate_hf_token() {
  "$PY" - <<'PY'
import os
import sys
from huggingface_hub import model_info, whoami

candidates = [
    ("HUGGINGFACE_TOKEN", os.environ.get("HUGGINGFACE_TOKEN")),
    ("HF_TOKEN", os.environ.get("HF_TOKEN")),
    ("HUGGING_FACE_HUB_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN")),
]
seen = set()
for name, token in candidates:
    if not token or token in seen:
        continue
    seen.add(token)
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    try:
        for model_id in ("google/t5gemma-2b-2b-ul2-it", "google/t5gemma-2-1b-1b"):
            model_info(model_id, files_metadata=False)
        whoami()
    except Exception:
        continue
    print(name)
    sys.exit(0)
sys.exit(1)
PY
}

wait_for_hf_token() {
  while true; do
    load_env_token
    selected_token_name="$(validate_hf_token 2>/dev/null || true)"
    if [[ -n "$selected_token_name" ]]; then
      case "$selected_token_name" in
        HUGGINGFACE_TOKEN)
          export HF_TOKEN="$HUGGINGFACE_TOKEN"
          ;;
        HF_TOKEN)
          export HF_TOKEN="$HF_TOKEN"
          ;;
        HUGGING_FACE_HUB_TOKEN)
          export HF_TOKEN="$HUGGING_FACE_HUB_TOKEN"
          ;;
      esac
      export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
      echo "HF token validated for gated T5Gemma using $selected_token_name."
      return 0
    fi
    if [[ "$WAIT_FOR_HF_TOKEN" != "1" ]]; then
      echo "HF token validation failed; continuing because WAIT_FOR_HF_TOKEN=0."
      return 0
    fi
    echo "HF token missing/invalid or lacks T5Gemma access; waiting."
    sleep "$HF_TOKEN_POLL_SECONDS"
  done
}

wait_for_gpu() {
  if [[ "$WAIT_FOR_GPU_FREE" != "1" ]]; then
    return 0
  fi
  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "GPU compute was idle for two polls; starting queued benchmark."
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

summarize_lr_grid() {
  LR_OUT_FOR_SUMMARY="$LR_OUT" "$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["LR_OUT_FOR_SUMMARY"])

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
    for pred in predictions or []:
        target = pred.get("target_grid")
        output = pred.get("predicted_grid")
        if not target:
            continue
        total += sum(len(row) for row in target)
        if output and shape(output) == shape(target):
            same_shape += 1
            for out_row, target_row in zip(output, target):
                matches += sum(1 for out_cell, target_cell in zip(out_row, target_row) if out_cell == target_cell)
    return matches, total, same_shape

rows = []
for path in sorted(out.glob("*.json")):
    data = json.loads(path.read_text())
    result = result_from(data)
    settings = data.get("args") or data.get("settings") or {}
    if not result or not str(result.get("name", "")).startswith("t5gemma_2b_lr"):
        continue
    matches, total, same_shape = pixel_metrics(result.get("eval_predictions") or [])
    lr = float(settings.get("learning_rate") or 0.0)
    rows.append(
        {
            "artifact": path.name,
            "lr": lr,
            "status": result.get("status"),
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
        }
    )

success = [row for row in rows if row["status"] == "success"]
if success:
    best = max(success, key=lambda row: (row["exact"], row["pixel_acc"], row["parse"], -(row["last10"] or 999.0)))
else:
    best = {"lr": 5e-5}

lines = [
    "# T5Gemma 2B Compact Text LR Grid",
    "",
    "Selection rule: exact-grid count, then strict target-denominator pixel accuracy, then parse count, then lower last-10 training loss.",
    "",
    "| LR | Status | Train used | Eval generated | Parse OK | Exact grid | Strict pixel | Step s | Tokens/s | VRAM MiB | Last10 loss | Artifact |",
    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for row in sorted(rows, key=lambda item: item["lr"]):
    lines.append(
        "| "
        + " | ".join(
            [
                f"{row['lr']:.0e}",
                str(row["status"] or ""),
                f"{row['train_used']}/{row['train_loaded']}",
                f"{row['eval_generated']}/{row['eval_loaded']}",
                f"{row['parse']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['exact']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['pixel_matches']}/{row['pixel_total']} ({row['pixel_acc']:.2%})" if row["pixel_total"] else "n/a",
                f"{row['seconds_per_step']:.3f}" if row["seconds_per_step"] is not None else "",
                f"{row['tokens_per_second']:.1f}" if row["tokens_per_second"] is not None else "",
                f"{row['peak_memory_mb']:.0f}" if row["peak_memory_mb"] is not None else "",
                f"{row['last10']:.4f}" if row["last10"] is not None else "",
                f"`{row['artifact']}`",
            ]
        )
        + " |"
    )
lines.extend(["", f"Selected LR: `{float(best['lr']):.0e}`", ""])
(out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
(out / "best_lr.txt").write_text(f"{float(best['lr']):.0e}\n", encoding="utf-8")
print(f"Selected T5Gemma LR: {float(best['lr']):.0e}")
print(f"Wrote {out / 'summary.md'}")
PY
}

summarize_long_runs() {
  LONG_OUT_FOR_SUMMARY="$LONG_OUT" "$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["LONG_OUT_FOR_SUMMARY"])

def result_from(data):
    if data.get("result"):
        return data["result"]
    if data.get("results"):
        return data["results"][0]
    return data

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
    for pred in predictions or []:
        target = pred.get("target_grid")
        output = pred.get("predicted_grid")
        if not target:
            continue
        total += sum(len(row) for row in target)
        if output and shape(output) == shape(target):
            same_shape += 1
            for out_row, target_row in zip(output, target):
                matches += sum(1 for out_cell, target_cell in zip(out_row, target_row) if out_cell == target_cell)
    return matches, total, same_shape

rows = []
for path in sorted(out.glob("*.json")):
    data = json.loads(path.read_text())
    result = result_from(data)
    if not result or "status" not in result:
        continue
    settings = data.get("settings") or data.get("args") or {}
    matches, total, same_shape = pixel_metrics(result.get("eval_predictions") or [])
    rows.append(
        {
            "artifact": path.name,
            "name": result.get("name") or "",
            "status": result.get("status") or "",
            "lr": settings.get("learning_rate"),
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
            "pixel_acc": matches / total if total else None,
            "same_shape": same_shape,
        }
    )

lines = [
    "# Qwen3.5 vs T5Gemma 2B 5000-Item Compact Text Run",
    "",
    "Strict pixel accuracy uses all target cells as the denominator; unparsed or wrong-shape outputs contribute zero matching pixels.",
    "",
    "| Model/run | LR | Status | Train used | Eval generated | Parse OK | Exact grid | Strict pixel | Same shape | Step s | Tokens/s | VRAM MiB | Last10 loss | Final loss | Artifact |",
    "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for row in rows:
    lines.append(
        "| "
        + " | ".join(
            [
                row["name"],
                f"{float(row['lr']):.0e}" if row["lr"] is not None else "",
                row["status"],
                f"{row['train_used']}/{row['train_loaded']}",
                f"{row['eval_generated']}/{row['eval_loaded']}",
                f"{row['parse']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['exact']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
                f"{row['pixel_matches']}/{row['pixel_total']} ({row['pixel_acc']:.2%})" if row["pixel_acc"] is not None else "n/a",
                f"{row['same_shape']}/{row['eval_generated']}" if row["eval_generated"] else "0/0",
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
summary = out / "summary.md"
summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {summary}")
PY
}

echo "Run root: $OUT"
echo "LR output: $LR_OUT"
echo "Long output: $LONG_OUT"
echo "Long run settings: train=$LONG_TRAIN_SAMPLES eval=$LONG_EVAL_SAMPLES steps=$LONG_STEPS warmup=$LONG_WARMUP_STEPS"
echo "Long run models: qwen3.5-4b, t5gemma-2b-2b-ul2-it, t5gemma-2-1b-1b"
echo "T5Gemma LR grid: $LR_VALUES"

wait_for_hf_token
wait_for_gpu

for lr in $LR_VALUES; do
  lr_label="${lr//./p}"
  lr_label="${lr_label//-/m}"
  run_cmd "t5gemma_2b_lr_$lr" "$PY" scripts/train_eval_seq2seq_text_lora.py \
    --output-dir "$LR_OUT" \
    --train-sample-count "$LR_TRAIN_SAMPLES" \
    --eval-sample-count "$LR_EVAL_SAMPLES" \
    --max-length "$MAX_LENGTH" \
    --max-target-length 1024 \
    --steps "$LR_STEPS" \
    --warmup-steps "$LR_WARMUP_STEPS" \
    --batch-size 1 \
    --gradient-accumulation-steps 2 \
    --learning-rate "$lr" \
    --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
    --eval-temperature 0.0 \
    --eval-top-p 1.0 \
    --eval-report-count 4 \
    --log-every-steps "$LOG_EVERY_STEPS" \
    --trust-remote-code \
    --allow-remote-model-files \
    --name "t5gemma_2b_lr${lr_label}_text_grid" \
    --model-path google/t5gemma-2b-2b-ul2-it
done

summarize_lr_grid
BEST_T5_LR="$(tr -d '[:space:]' < "$LR_OUT/best_lr.txt" 2>/dev/null || true)"
if [[ -z "$BEST_T5_LR" ]]; then
  BEST_T5_LR="5e-5"
fi
T5GEMMA2_1B_LR="${T5GEMMA2_1B_LR:-$BEST_T5_LR}"
BEST_T5_LR_LABEL="${BEST_T5_LR//./p}"
BEST_T5_LR_LABEL="${BEST_T5_LR_LABEL//-/m}"
echo "Using T5Gemma LR for long run: $BEST_T5_LR"
T5GEMMA2_1B_LR_LABEL="${T5GEMMA2_1B_LR//./p}"
T5GEMMA2_1B_LR_LABEL="${T5GEMMA2_1B_LR_LABEL//-/m}"
echo "Using T5Gemma2 1B LR for long run: $T5GEMMA2_1B_LR"

run_cmd "qwen35_4b_5000" "$PY" scripts/train_eval_qwen35_text_lora.py \
  --output-dir "$LONG_OUT" \
  --train-sample-count "$LONG_TRAIN_SAMPLES" \
  --eval-sample-count "$LONG_EVAL_SAMPLES" \
  --max-length "$MAX_LENGTH" \
  --steps "$LONG_STEPS" \
  --warmup-steps "$LONG_WARMUP_STEPS" \
  --batch-size 1 \
  --gradient-accumulation-steps 2 \
  --learning-rate "$QWEN35_LR" \
  --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --eval-report-count 8 \
  --log-every-steps "$LOG_EVERY_STEPS" \
  --name qwen35_4b_text_5000items_lr5em5 \
  --model-path /media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b

run_cmd "t5gemma_2b_5000" "$PY" scripts/train_eval_seq2seq_text_lora.py \
  --output-dir "$LONG_OUT" \
  --train-sample-count "$LONG_TRAIN_SAMPLES" \
  --eval-sample-count "$LONG_EVAL_SAMPLES" \
  --max-length "$MAX_LENGTH" \
  --max-target-length 1024 \
  --steps "$LONG_STEPS" \
  --warmup-steps "$LONG_WARMUP_STEPS" \
  --batch-size 1 \
  --gradient-accumulation-steps 2 \
  --learning-rate "$BEST_T5_LR" \
  --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --eval-report-count 8 \
  --log-every-steps "$LOG_EVERY_STEPS" \
  --trust-remote-code \
  --allow-remote-model-files \
  --name "t5gemma_2b_text_5000items_lr${BEST_T5_LR_LABEL}" \
  --model-path google/t5gemma-2b-2b-ul2-it

run_cmd "t5gemma2_1b_5000" "$PY" scripts/train_eval_seq2seq_text_lora.py \
  --output-dir "$LONG_OUT" \
  --train-sample-count "$LONG_TRAIN_SAMPLES" \
  --eval-sample-count "$LONG_EVAL_SAMPLES" \
  --max-length "$MAX_LENGTH" \
  --max-target-length 1024 \
  --steps "$LONG_STEPS" \
  --warmup-steps "$LONG_WARMUP_STEPS" \
  --batch-size 1 \
  --gradient-accumulation-steps 2 \
  --learning-rate "$T5GEMMA2_1B_LR" \
  --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS" \
  --eval-max-input-length "$T5GEMMA2_1B_EVAL_MAX_INPUT_LENGTH" \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --eval-report-count 8 \
  --log-every-steps "$LOG_EVERY_STEPS" \
  --attn-implementation sdpa \
  --trust-remote-code \
  --allow-remote-model-files \
  --name "t5gemma2_1b_text_5000items_lr${T5GEMMA2_1B_LR_LABEL}" \
  --model-path google/t5gemma-2-1b-1b

summarize_long_runs
echo "All queued Qwen3.5/T5Gemma follow-up work finished: $(date --iso-8601=seconds)"
