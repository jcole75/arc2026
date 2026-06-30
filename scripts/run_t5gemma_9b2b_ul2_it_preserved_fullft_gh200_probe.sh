#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-t5gemma_9b2b_ul2_it_preserved_fullft_8192x1024_probe_${RUN_STAMP}}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/$RUN_NAME}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/t5gemma}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/media/jcole75/8T/hf_cache}"
SOURCE_MODEL="${SOURCE_MODEL:-google/t5gemma-9b-2b-ul2-it}"
NUMERIC_TOKENIZER_REPO="${NUMERIC_TOKENIZER_REPO:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
NUMERIC_MODEL_DIR="${NUMERIC_MODEL_DIR:-$MODEL_BASE/t5gemma-9b-2b-ul2-it-numericchars-ul2preserved}"
PRESERVED_UNUSED_COUNT="${PRESERVED_UNUSED_COUNT:-100}"
PRESERVED_LOWERCASE_TOKENS="${PRESERVED_LOWERCASE_TOKENS:-abcdefghij}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-8192}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
PROBE_STEPS="${PROBE_STEPS:-1}"
PROBE_ADAFACTOR_BATCH_SIZES="${PROBE_ADAFACTOR_BATCH_SIZES-1 2 3 4 6 8}"
PROBE_ADAMW_BATCH_SIZES="${PROBE_ADAMW_BATCH_SIZES-1}"
PROBE_SGD_BATCH_SIZES="${PROBE_SGD_BATCH_SIZES-}"
PROBE_ATTENTION_IMPLEMENTATION="${PROBE_ATTENTION_IMPLEMENTATION:-sdpa}"
PROBE_LEARNING_RATE="${PROBE_LEARNING_RATE:-5e-6}"
PROBE_WEIGHT_DECAY="${PROBE_WEIGHT_DECAY:-0.0}"

cd "$ROOT_DIR"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

mkdir -p "$RUN_ROOT" "$MODEL_BASE" "$HF_CACHE_DIR"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

{
  echo "run_name=$RUN_NAME"
  echo "source_model=$SOURCE_MODEL"
  echo "numeric_model_dir=$NUMERIC_MODEL_DIR"
  echo "tokenizer_mode=preserve_ul2_numericchars"
  echo "preserved_unused_count=$PRESERVED_UNUSED_COUNT"
  echo "preserved_lowercase_tokens=$PRESERVED_LOWERCASE_TOKENS"
  echo "max_input_length=$MAX_INPUT_LENGTH"
  echo "max_target_length=$MAX_TARGET_LENGTH"
  echo "probe_steps=$PROBE_STEPS"
  echo "probe_adafactor_batch_sizes=$PROBE_ADAFACTOR_BATCH_SIZES"
  echo "probe_adamw_batch_sizes=$PROBE_ADAMW_BATCH_SIZES"
  echo "probe_sgd_batch_sizes=$PROBE_SGD_BATCH_SIZES"
  echo "probe_attention_implementation=$PROBE_ATTENTION_IMPLEMENTATION"
  echo "probe_learning_rate=$PROBE_LEARNING_RATE"
  echo "probe_weight_decay=$PROBE_WEIGHT_DECAY"
} > "$RUN_ROOT/experiment_manifest.txt"

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 9B/2B UL2-IT preserved numericchars full-FT probe"
echo "run_root=$RUN_ROOT"
echo "source_model=$SOURCE_MODEL"
echo "numeric_model_dir=$NUMERIC_MODEL_DIR"
echo "context: input=$MAX_INPUT_LENGTH target=$MAX_TARGET_LENGTH"
echo "batch probes: adafactor=[$PROBE_ADAFACTOR_BATCH_SIZES] adamw=[$PROBE_ADAMW_BATCH_SIZES] sgd=[$PROBE_SGD_BATCH_SIZES]"
echo "======================================================================"

df -h "$RUN_ROOT" "$MODEL_BASE" "$HF_CACHE_DIR" 2>&1 | tee "$RUN_ROOT/disk_before.log" || true
nvidia-smi 2>&1 | tee "$RUN_ROOT/nvidia_smi_before.log" || true

needs_prepare=1
if [[ -f "$NUMERIC_MODEL_DIR/config.json" && -f "$NUMERIC_MODEL_DIR/model.safetensors.index.json" && -f "$NUMERIC_MODEL_DIR/nvarc_export_metadata.json" ]]; then
  if "$PYTHON_BIN" - "$NUMERIC_MODEL_DIR/nvarc_export_metadata.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
metadata = json.loads(path.read_text())
raise SystemExit(0 if metadata.get("tokenizer_mode") == "preserve_ul2_numericchars" else 1)
PY
  then
    needs_prepare=0
  fi
fi

if [[ "${FORCE_PREPARE_NUMERIC_MODEL:-false}" =~ ^(1|true|yes|on)$ ]]; then
  needs_prepare=1
fi

if (( needs_prepare )); then
  echo "[$(date -Is)] Preparing UL2-preserving numericchars checkpoint"
  prepare_args=(
    "$ROOT_DIR/scripts/prepare_t5gemma2_numericchars_dropvision.py"
    --source-model "$SOURCE_MODEL"
    --numeric-tokenizer-repo "$NUMERIC_TOKENIZER_REPO"
    --tokenizer-mode preserve_ul2_numericchars
    --preserved-unused-count "$PRESERVED_UNUSED_COUNT"
    --preserved-lowercase-tokens "$PRESERVED_LOWERCASE_TOKENS"
    --model-max-length "$MAX_INPUT_LENGTH"
    --output-dir "$NUMERIC_MODEL_DIR"
    --cache-dir "$HF_CACHE_DIR"
  )
  if [[ -e "$NUMERIC_MODEL_DIR" ]]; then
    prepare_args+=(--force)
  fi
  "$PYTHON_BIN" "${prepare_args[@]}" 2>&1 | tee "$RUN_ROOT/prepare_numericchars_ul2preserved.log"
else
  echo "[$(date -Is)] Reusing prepared UL2-preserving numericchars checkpoint: $NUMERIC_MODEL_DIR"
fi

"$PYTHON_BIN" - "$NUMERIC_MODEL_DIR" <<'PY' 2>&1 | tee "$RUN_ROOT/tokenizer_smoke.log"
import json
import sys
from pathlib import Path

from src.modules.hf_compat import load_auto_tokenizer_with_local_fallback

model_dir = Path(sys.argv[1])
tok = load_auto_tokenizer_with_local_fallback(str(model_dir))
metadata = json.loads((model_dir / "nvarc_export_metadata.json").read_text())
tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<2mass>", "[@BOS@]", "<unused0>", "<start_of_turn>", "<end_of_turn>", "0", "9", "\n", "=", ";", "a", "j"]
print("vocab_size", len(tok))
print("metadata_vocab_size", metadata.get("vocab_size"))
for token in tokens:
    print(repr(token), tok.convert_tokens_to_ids(token), "special", token in set(tok.all_special_tokens))
print("encoded_sample", tok("0123456789\n=;abcdefghij", add_special_tokens=False).input_ids)
PY

if [[ "${PREPARE_ONLY:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "PREPARE_ONLY=true; stopping after checkpoint preparation."
  exit 0
fi

PROBE_JSONL="$RUN_ROOT/fullft_probe.jsonl"
: > "$PROBE_JSONL"

run_probe() {
  local optimizer="$1"
  local batch_size="$2"
  echo "[$(date -Is)] probe optimizer=$optimizer batch_size=$batch_size" | tee -a "$RUN_ROOT/probe_status.log"
  set +e
  "$PYTHON_BIN" "$ROOT_DIR/scripts/probe_t5gemma_9b2b_fullft_batch.py" \
    --model-path "$NUMERIC_MODEL_DIR" \
    --optimizer "$optimizer" \
    --learning-rate "$PROBE_LEARNING_RATE" \
    --weight-decay "$PROBE_WEIGHT_DECAY" \
    --batch-size "$batch_size" \
    --max-input-length "$MAX_INPUT_LENGTH" \
    --max-target-length "$MAX_TARGET_LENGTH" \
    --steps "$PROBE_STEPS" \
    --attn-implementation "$PROBE_ATTENTION_IMPLEMENTATION" \
    2>&1 | tee -a "$PROBE_JSONL"
  local status=${PIPESTATUS[0]}
  set -e
  echo "[$(date -Is)] probe_done optimizer=$optimizer batch_size=$batch_size status=$status" | tee -a "$RUN_ROOT/probe_status.log"
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | tee -a "$RUN_ROOT/probe_gpu_snapshots.log" || true
}

for batch_size in $PROBE_ADAFACTOR_BATCH_SIZES; do
  run_probe adafactor "$batch_size"
done
for batch_size in $PROBE_ADAMW_BATCH_SIZES; do
  run_probe adamw "$batch_size"
done
for batch_size in $PROBE_SGD_BATCH_SIZES; do
  run_probe sgd "$batch_size"
done

"$PYTHON_BIN" - "$PROBE_JSONL" "$RUN_ROOT/best_probe.json" <<'PY' 2>&1 | tee "$RUN_ROOT/probe_summary.log"
import json
import sys
from pathlib import Path

jsonl = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = []
for raw in jsonl.read_text(errors="replace").splitlines():
    text = raw.strip()
    if not text.startswith("{"):
        continue
    try:
        rows.append(json.loads(text))
    except json.JSONDecodeError:
        continue

ok_rows = [row for row in rows if row.get("ok") and row.get("tokens_per_second") is not None]
best = max(ok_rows, key=lambda row: float(row["tokens_per_second"])) if ok_rows else None
summary = {"all_results": rows, "best": best}
out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
if best:
    print(
        "BEST optimizer={optimizer} batch_size={batch_size} tokens_per_second={tokens_per_second:.2f} peak_gb={peak_gb:.2f}".format(
            **best
        )
    )
else:
    print("BEST none")
PY

df -h "$RUN_ROOT" "$MODEL_BASE" "$HF_CACHE_DIR" 2>&1 | tee "$RUN_ROOT/disk_after.log" || true
nvidia-smi 2>&1 | tee "$RUN_ROOT/nvidia_smi_after.log" || true
echo "[$(date -Is)] full-FT probe complete: $RUN_ROOT"
