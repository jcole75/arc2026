#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/jcole75/arc2026"
PY="/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python"
OUT="${OUT:-$ROOT/benchmark_results/qwen_t5gemma_text_long_20260427}"
STEPS="${STEPS:-512}"
WARMUP_STEPS="${WARMUP_STEPS:-32}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-1024}"
EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
MAX_LENGTH="${MAX_LENGTH:-10240}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-700}"
LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-64}"
WAIT_FOR_GPU_FREE="${WAIT_FOR_GPU_FREE:-1}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
WAIT_FOR_HF_TOKEN="${WAIT_FOR_HF_TOKEN:-1}"
HF_TOKEN_POLL_SECONDS="${HF_TOKEN_POLL_SECONDS:-300}"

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
from huggingface_hub import whoami, model_info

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
        for model_id in ("google/t5gemma-2b-2b-ul2-it", "google/t5gemma-2-4b-4b"):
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
      echo "HF token validated for gated T5Gemma models using $selected_token_name."
      return 0
    fi
    if [[ "$WAIT_FOR_HF_TOKEN" != "1" ]]; then
      echo "HF token validation failed; continuing anyway because WAIT_FOR_HF_TOKEN=0."
      return 0
    fi
    echo "HF token missing/invalid or lacks access to gated T5Gemma models; waiting."
    sleep "$HF_TOKEN_POLL_SECONDS"
  done
}

mkdir -p "$OUT"
cd "$ROOT" || exit 1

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
        echo "GPU compute was idle for two polls; starting benchmark."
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

common_causal_args=(
  scripts/train_eval_qwen35_text_lora.py
  --output-dir "$OUT"
  --train-sample-count "$TRAIN_SAMPLES"
  --eval-sample-count "$EVAL_SAMPLES"
  --max-length "$MAX_LENGTH"
  --steps "$STEPS"
  --warmup-steps "$WARMUP_STEPS"
  --batch-size 1
  --gradient-accumulation-steps 2
  --learning-rate 5e-5
  --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS"
  --eval-temperature 0.0
  --eval-top-p 1.0
  --eval-report-count 4
  --log-every-steps "$LOG_EVERY_STEPS"
)

common_seq2seq_args=(
  scripts/train_eval_seq2seq_text_lora.py
  --output-dir "$OUT"
  --train-sample-count "$TRAIN_SAMPLES"
  --eval-sample-count "$EVAL_SAMPLES"
  --max-length "$MAX_LENGTH"
  --max-target-length 1024
  --steps "$STEPS"
  --warmup-steps "$WARMUP_STEPS"
  --batch-size 1
  --gradient-accumulation-steps 2
  --learning-rate 5e-5
  --eval-max-new-tokens "$EVAL_MAX_NEW_TOKENS"
  --eval-temperature 0.0
  --eval-top-p 1.0
  --eval-report-count 4
  --log-every-steps "$LOG_EVERY_STEPS"
  --trust-remote-code
)

wait_for_hf_token
wait_for_gpu

run_cmd "qwen3_4b" "$PY" "${common_causal_args[@]}" \
  --name qwen3_4b_text_long \
  --model-path /media/jcole75/Acer/arc2026-models/qwen/qwen3-4b

run_cmd "qwen35_4b" "$PY" "${common_causal_args[@]}" \
  --name qwen35_4b_text_long \
  --model-path /media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b

run_cmd "t5gemma_2b_2b_ul2_it" "$PY" "${common_seq2seq_args[@]}" \
  --name t5gemma_2b_2b_ul2_it_text_long \
  --model-path google/t5gemma-2b-2b-ul2-it \
  --allow-remote-model-files

run_cmd "t5gemma2_4b_4b" "$PY" "${common_seq2seq_args[@]}" \
  --name t5gemma2_4b_4b_text_long \
  --model-path google/t5gemma-2-4b-4b \
  --allow-remote-model-files

run_cmd "gemma4_e4b_it" "$PY" "${common_causal_args[@]}" \
  --name gemma4_e4b_it_text_long \
  --model-path google/gemma-4-E4B-it \
  --allow-remote-model-files

OUT_FOR_SUMMARY="$OUT" "$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT_FOR_SUMMARY"])
rows = []
for path in sorted(out.glob("*.json")):
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    result = data.get("result") or data
    if "results" in data and data["results"]:
        result = data["results"][0]
    if not isinstance(result, dict) or "status" not in result:
        continue
    rows.append((path.name, result))

lines = [
    "# Qwen/T5Gemma/Gemma4 Compact Text Long Benchmark",
    "",
    "Generated from `scripts/run_qwen_gemma_text_long_benchmark.sh`.",
    "",
    "| Artifact | Model/run | Status | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | VRAM MiB | Last10 loss | Final loss |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for artifact, result in rows:
    eval_generated = result.get("eval_rows_generated") or 0
    eval_loaded = result.get("eval_rows_loaded") or 0
    parse_ok = result.get("eval_parse_ok") or 0
    exact = result.get("eval_exact_grid_matches") or 0
    train_used = result.get("train_rows_used") or 0
    train_loaded = result.get("train_rows_loaded") or 0
    lines.append(
        "| "
        + " | ".join(
            [
                f"`{artifact}`",
                str(result.get("name") or ""),
                str(result.get("status") or ""),
                f"{train_used}/{train_loaded}",
                f"{eval_generated}/{eval_loaded}",
                f"{parse_ok}/{eval_generated}" if eval_generated else "0/0",
                f"{exact}/{eval_generated}" if eval_generated else "0/0",
                f"{result.get('seconds_per_step'):.3f}" if result.get("seconds_per_step") is not None else "",
                f"{result.get('tokens_per_second'):.1f}" if result.get("tokens_per_second") is not None else "",
                f"{result.get('peak_memory_mb'):.0f}" if result.get("peak_memory_mb") is not None else "",
                f"{result.get('mean_loss_last_10'):.4f}" if result.get("mean_loss_last_10") is not None else "",
                f"{result.get('final_loss'):.4f}" if result.get("final_loss") is not None else "",
            ]
        )
        + " |"
    )
    if result.get("error"):
        lines.extend(["", f"`{result.get('name')}` error:", "", "```text", str(result["error"]), "```", ""])
summary = out / "summary.md"
summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {summary}")
PY
