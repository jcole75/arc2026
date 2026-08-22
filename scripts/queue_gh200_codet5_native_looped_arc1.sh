#!/usr/bin/env bash
set -Eeuo pipefail

# Native CodeT5-small comparison on the exact ARC1 easy24 DRM task/view set.
# All arms use the pretrained checkpoint's original tokenizer for both input
# and target. The recurrent arms retain the entire encoder/shared embedding/
# LM head and share selected pretrained decoder blocks across repeated passes.
# The untouched source checkpoint is also evaluated before any ARC1 updates.

BASE="${ARC_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${ARC_ROOT:-$BASE/repo_codet5_native_20260815}"
PY="${ARC_PYTHON:-$BASE/venv/bin/python}"
MODEL="${CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
MODEL_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
TOKENIZER_SHA256="e2baea4c9bfcba335e7a684519d9501918a4df4afdd594c2d3e2eecfa7aee84b"
DATA="${CODET5_ARC1_DATA:-$BASE/data/codet5_arc1_easy24_drm_aug32_20260815}"
DATA_MANIFEST_SHA256="5a5a6f9463058bed0fd196c0fdfc1b8168d6572dcaecb98e59a5ebc455beaa10"
DEPENDENCY="${CODET5_DEPENDENCY:-$BASE/runs/drm_w1280_codet5_edit_factorial_arc1easy24_20260815}"
RUN="${CODET5_RUN_ROOT:-$BASE/runs/codet5_native_looped_arc1easy24_20260815}"
STEPS="${CODET5_STEPS:-3500}"
BATCH="${CODET5_BATCH_SIZE:-32}"
EVAL_BATCH="${CODET5_EVAL_BATCH_SIZE:-128}"
POLL_SECONDS="${CODET5_QUEUE_POLL_SECONDS:-30}"

declare -A MODULE=(
  [control]=codet5_small
  [loop2]=codet5_small_loop2
  [loop3]=codet5_small_loop3
)
ARMS=(loop2 loop3 control)

test -x "$PY"
test -s "$MODEL/model.safetensors"
test -s "$MODEL/tokenizer.json"
test -s "$DATA/codet5_arc_subset_manifest.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$MODEL_SHA256" "$MODEL/model.safetensors" | sha256sum --check --status
printf '%s  %s\n' "$TOKENIZER_SHA256" "$MODEL/tokenizer.json" | sha256sum --check --status
printf '%s  %s\n' "$DATA_MANIFEST_SHA256" "$DATA/codet5_arc_subset_manifest.json" | sha256sum --check --status

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/QUEUED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

echo "[codet5-native] queued behind $DEPENDENCY"
while [[ ! -s "$DEPENDENCY/COMPLETE" ]]; do
  if [[ -s "$DEPENDENCY/FAILED" ]]; then
    echo "[codet5-native] dependency failed: $DEPENDENCY" >&2
    exit 1
  fi
  sleep "$POLL_SECONDS"
done

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then
    idle_polls=$((idle_polls + 1))
  else
    idle_polls=0
    echo "[codet5-native] waiting for released GPU; active PIDs: $busy"
  fi
  sleep 5
done

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export ARC_DISABLE_TQDM=1
export ARC_ENABLE_WANDB=0
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$BASE/cache/huggingface"
export HF_HUB_CACHE="$BASE/cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"
export CODET5_SMALL_MODEL_PATH="$MODEL"
export MODEL_PATHS="$MODEL"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME"

contract_files=(
  src/modules/looped_seq2seq_decoder.py
  src/modules/training_worker.py
  src/modules/inference_worker.py
  src/modules/config/model_configs/codet5_small.py
  src/modules/config/model_configs/codet5_small_loop2.py
  src/modules/config/model_configs/codet5_small_loop3.py
  scripts/build_codet5_arc_subset_dataset.py
  scripts/evaluate_codet5_arc_subset.py
  scripts/queue_gh200_codet5_native_looped_arc1.sh
)
contract_temporary="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_temporary"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_temporary" || {
    echo "[codet5-native] immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_temporary"
else
  mv "$contract_temporary" "$RUN/source_contract.sha256"
fi

"$PY" - "$RUN/program_manifest.json" "$MODEL" "$DATA" "$DEPENDENCY" "$STEPS" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

path, model, data, dependency, steps, batch = sys.argv[1:]
payload = {
    "format_version": 1,
    "experiment": "native_codet5_small_looped_decoder_arc1easy24",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"], text=True
    ).strip(),
    "source_model": str(Path(model).resolve()),
    "dataset": str(Path(data).resolve()),
    "dependency": str(Path(dependency).resolve()),
    "tokenizer_contract": "original_codet5_input_and_output",
    "prompt_format": "legacy",
    "arms": {
        "source_unmodified": {
            "decoder": "all eight distinct pretrained blocks",
            "updates": 0,
        },
        "control": {"decoder": "all eight distinct pretrained blocks"},
        "loop2": {"decoder": "pretrained blocks [0,7] repeated four times", "effective_depth": 8},
        "loop3": {"decoder": "pretrained blocks [0,3,7] repeated three times", "effective_depth": 9},
    },
    "steps": int(steps),
    "batch_size": int(batch),
    "evaluation_scope": "same 24 target-tuned ARC1 tasks; canonical plus DRM D4/color views",
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
target = Path(path)
if target.exists() and target.read_text(encoding="utf-8") != text:
    raise SystemExit("immutable program manifest changed")
if not target.exists():
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
print(text, end="")
PY

update_summary() {
  "$PY" - "$RUN" "$STEPS" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
batch = int(sys.argv[3])
rows = []
source_evaluation_path = root / "source_unmodified" / "exact_eval.json"
if source_evaluation_path.is_file():
    evaluation = json.loads(source_evaluation_path.read_text(encoding="utf-8"))
    rows.append({
        "arm": "source_unmodified",
        "train_loss": None,
        "train_accuracy_pct": None,
        "train_runtime_seconds": 0.0,
        "train_steps_per_second": None,
        **evaluation["metrics"],
        "generation_seconds": evaluation["elapsed_seconds"],
        "parameter_count": evaluation.get("parameter_count"),
    })
for arm in ("control", "loop2", "loop3"):
    training_path = root / arm / "training_metrics.json"
    evaluation_path = root / arm / "exact_eval.json"
    if not training_path.is_file() or not evaluation_path.is_file():
        continue
    training = json.loads(training_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    rows.append({
        "arm": arm,
        "train_loss": training.get("loss_train_final"),
        "train_accuracy_pct": training.get("accuracy_pct_final"),
        "train_runtime_seconds": training.get("train_runtime"),
        "train_steps_per_second": training.get("train_steps_per_second"),
        **evaluation["metrics"],
        "generation_seconds": evaluation["elapsed_seconds"],
        "parameter_count": training.get("param_count_total"),
    })
summary = {
    "format_version": 1,
    "status": "complete" if len(rows) == 4 else "running",
    "experiment": "native_codet5_small_looped_decoder_arc1easy24",
    "tokenizer_contract": "original_codet5_input_and_output",
    "protocol": {"steps": steps, "batch_size": batch, "target_tuned": True},
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
}

run_arm() {
  local arm="$1"
  local arm_root="$RUN/$arm"
  local checkpoint="$arm_root/checkpoint"
  mkdir -p "$arm_root"
  export MODEL_CONFIG_MODULES="${MODULE[$arm]}"

  if [[ ! -s "$checkpoint/model.safetensors" ]]; then
    local resume_args=()
    local latest
    latest="$(find "$checkpoint" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1 || true)"
    [[ -n "$latest" ]] && resume_args+=(--resume_from_checkpoint "$latest")
    echo "[codet5-native] train arm=$arm module=${MODULE[$arm]} steps=$STEPS batch=$BATCH"
    "$PY" -u -m src.modules.training_worker \
      --model_path "$MODEL" \
      --train_data_path "$DATA" \
      --reload_path "$checkpoint" \
      --timeout 14400 \
      --num_train_epochs 1000 \
      --per_device_train_batch_size "$BATCH" \
      --per_device_eval_batch_size "$EVAL_BATCH" \
      --gradient_accumulation_steps 1 \
      --learning_rate 5e-5 \
      --weight_decay 0.01 \
      --optimizer adamw \
      --lr_scheduler_type linear \
      --warmup_ratio 0.1 \
      --save_steps 500 \
      --logging_steps 25 \
      --max_input_length 3200 \
      --max_target_length 800 \
      --enable_token_filtering \
      --preprocessing_num_workers 4 \
      --dataloader_num_workers 4 \
      --use_bf16 \
      --seed 0 \
      --label_smoothing 0 \
      --eval_strategy steps \
      --eval_steps 500 \
      --save_strategy steps \
      --max_steps "$STEPS" \
      --save_total_limit 3 \
      --metrics_output "$arm_root/training_metrics.json" \
      --loss_variant focal \
      --focal_gamma 1.0 \
      --focal_alpha 0.2 \
      "${resume_args[@]}" \
      2>&1 | tee -a "$arm_root/train.log"
  fi

  if [[ ! -s "$arm_root/exact_eval.json" ]]; then
    echo "[codet5-native] exact evaluation arm=$arm"
    "$PY" -u scripts/evaluate_codet5_arc_subset.py \
      --model "$checkpoint" \
      --dataset "$DATA" \
      --output "$arm_root/exact_eval.json" \
      --split train \
      --batch-size "$EVAL_BATCH" \
      --max-new-tokens 64 \
      2>&1 | tee -a "$arm_root/eval.log"
  fi
  printf '%s\n' "$(date --iso-8601=seconds)" >"$arm_root/COMPLETE"
  update_summary
}

run_source_control() {
  local arm_root="$RUN/source_unmodified"
  mkdir -p "$arm_root"
  if [[ ! -s "$arm_root/exact_eval.json" ]]; then
    echo "[codet5-native] exact evaluation arm=source_unmodified updates=0"
    "$PY" -u scripts/evaluate_codet5_arc_subset.py \
      --model "$MODEL" \
      --dataset "$DATA" \
      --output "$arm_root/exact_eval.json" \
      --split train \
      --batch-size "$EVAL_BATCH" \
      --max-new-tokens 64 \
      2>&1 | tee -a "$arm_root/eval.log"
  fi
  printf '%s\n' "$(date --iso-8601=seconds)" >"$arm_root/COMPLETE"
  update_summary
}

run_source_control
for arm in "${ARMS[@]}"; do
  run_arm "$arm"
done

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/COMPLETE"
echo "[codet5-native] complete: $RUN"
