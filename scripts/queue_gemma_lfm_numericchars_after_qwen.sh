#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${NUMERICCHARS_CAUSAL_PYTHON:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}"
WAIT_QWEN_SESSION="${WAIT_QWEN_SESSION:-qwen35_numericchars_1k}"
WAIT_DOWNLOAD_SESSION="${WAIT_DOWNLOAD_SESSION:-download_gemma_lfm}"

RAW_GEMMA="${RAW_GEMMA:-/media/jcole75/8T/arc2026-models/raw/unsloth--gemma-4-12b-it}"
RAW_LFM="${RAW_LFM:-/media/jcole75/8T/arc2026-models/raw/unsloth--LFM2-8B-A1B}"
OUT_GEMMA="${OUT_GEMMA:-/media/jcole75/8T/arc2026-models/gemma/gemma-4-12b-it-numericchars-textonly}"
OUT_LFM="${OUT_LFM:-/media/jcole75/8T/arc2026-models/lfm/LFM2-8B-A1B-numericchars-textonly}"

export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/media/jcole75/8T/hf_cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_cache/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/media/jcole75/8T/hf_cache/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-/media/jcole75/8T/hf_cache/xet}"
export TMPDIR="${TMPDIR:-/media/jcole75/8T/tmp/numericchars_queue}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/media/jcole75/8T/cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-/media/jcole75/8T/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/media/jcole75/8T/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/media/jcole75/8T/cache/cuda}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/media/jcole75/8T/cache/pip}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/media/jcole75/8T/cache/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/media/jcole75/8T/cache/numba}"
export WANDB_DIR="${WANDB_DIR:-/media/jcole75/8T/cache/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/media/jcole75/8T/cache/wandb-cache}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-/media/jcole75/8T/cache/wandb-config}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$HF_XET_CACHE"

cd "$ROOT_DIR"

echo "[$(date -Is)] queue storage tmp=$TMPDIR xdg=$XDG_CACHE_HOME torch=$TORCH_HOME triton=$TRITON_CACHE_DIR cuda=$CUDA_CACHE_PATH pip=$PIP_CACHE_DIR hf=$HF_HOME xet=$HF_XET_CACHE"
df -h / /media/jcole75/8T 2>/dev/null || true

wait_for_tmux() {
  local session="$1"
  if ! tmux has-session -t "$session" 2>/dev/null; then
    echo "[$(date -Is)] tmux session '$session' not active; continuing."
    return 0
  fi
  echo "[$(date -Is)] waiting for tmux session '$session'..."
  while tmux has-session -t "$session" 2>/dev/null; do
    sleep 60
  done
  echo "[$(date -Is)] tmux session '$session' finished."
}

export_model() {
  local raw="$1"
  local out="$2"
  local label="$3"
  if [[ -f "$out/config.json" && -f "$out/model.safetensors.index.json" ]]; then
    echo "[$(date -Is)] $label export already exists: $out"
    return 0
  fi
  if [[ ! -f "$raw/model.safetensors" && ! -f "$raw/model.safetensors.index.json" ]]; then
    echo "[$(date -Is)] $label raw checkpoint is missing model weights under $raw"
    return 1
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] exporting $label numericchars text-only: $raw -> $out"
  "$PYTHON_BIN" scripts/export_numericchars_causal_lm.py \
    --source "$raw" \
    --output "$out" \
    --model-max-length "${NUMERICCHARS_MAX_LENGTH:-2048}" \
    --max-generation-length "${NUMERICCHARS_MAX_GENERATION_LENGTH:-1024}" \
    --max-shard-size-gb "${NUMERICCHARS_EXPORT_MAX_SHARD_GB:-5}"
}

smoke_load() {
  local model_path="$1"
  local label="$2"
  echo "[$(date -Is)] smoke-loading $label: $model_path"
  MODEL_PATH="$model_path" MODEL_LABEL="$label" "$PYTHON_BIN" - <<'PY'
import os
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

path = os.environ["MODEL_PATH"]
label = os.environ["MODEL_LABEL"]
cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
kwargs = {
    "trust_remote_code": True,
    "device_map": {"": 0},
    "quantization_config": BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    ),
}
try:
    kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
except TypeError:
    kwargs.pop("attn_implementation", None)
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
model.eval()
inputs = tok("012=34", return_tensors="pt")
inputs = {k: v.to(model.device) for k, v in inputs.items()}
with torch.no_grad():
    out = model(**inputs)
print(label, type(model).__name__, getattr(cfg, "model_type", None), tuple(out.logits.shape), "vocab", len(tok))
del model
torch.cuda.empty_cache()
PY
}

run_if_ready() {
  local model_path="$1"
  local label="$2"
  local wrapper="$3"
  if ! smoke_load "$model_path" "$label"; then
    echo "[$(date -Is)] smoke-load failed for $label; skipping run."
    return 1
  fi
  echo "[$(date -Is)] starting $label run..."
  if ! bash "$wrapper"; then
    echo "[$(date -Is)] $label run failed."
    return 1
  fi
  return 0
}

wait_for_tmux "$WAIT_DOWNLOAD_SESSION"
wait_for_tmux "$WAIT_QWEN_SESSION"

export_model "$RAW_GEMMA" "$OUT_GEMMA" "Gemma4-12B" || echo "[$(date -Is)] Gemma export failed."
export_model "$RAW_LFM" "$OUT_LFM" "LFM2-8B-A1B" || echo "[$(date -Is)] LFM export failed."

overall_status=0
run_if_ready "$OUT_GEMMA" "Gemma4-12B" "$ROOT_DIR/scripts/run_gemma4_12b_numericchars_pretrain1k_ttt_airv.sh" || overall_status=1
run_if_ready "$OUT_LFM" "LFM2-8B-A1B" "$ROOT_DIR/scripts/run_lfm2_8b_a1b_numericchars_pretrain1k_ttt_airv.sh" || overall_status=1

echo "[$(date -Is)] Gemma/LFM numericchars queue finished with status=$overall_status."
exit "$overall_status"
