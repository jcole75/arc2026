#!/usr/bin/env bash
set -Eeuo pipefail

# Long matched W512-C4 support-conditioning repeat on ARC1 easy24.
# The CodeT5 arm uses the project-trained CodeT5 tokenizer/encoder for its
# support branch; the native CodeT5 decoder-loop comparison is a separate run.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_20260815}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
DATA="${DRM_DATA_PATH:-$BASE/data/arc1_easy24_aug32_codet5_20260815}"
CODET5_MODEL="${DRM_CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
DEPENDENCY="${DRM_DEPENDENCY:-$BASE/runs/codet5_native_looped_arc1easy24_20260815}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w512_support_codet5_arc1easy24_12k_20260815}"
STEPS="${DRM_TTT_MAX_STEPS:-12000}"
MICROBATCH="${DRM_TTT_MICROBATCH:-16}"
ACCUMULATION="${DRM_GRADIENT_ACCUMULATION_STEPS:-4}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"
POLL_SECONDS="${DRM_QUEUE_POLL_SECONDS:-30}"

declare -A CONFIG=(
  [control64]=cfg_local_arc1_easy_support_eval
  [se128]=cfg_local_arc1_easy_support_eval_se128
  [codet5_frozen]=cfg_local_arc1_easy_support_eval_codet5
)
ARMS=(control64 se128 codet5_frozen)

test -x "$PY"
test -s "$DATA/train/dataset.json"
test -s "$DATA/test/dataset.json"
test -s "$CODET5_MODEL/model.safetensors"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5_MODEL/model.safetensors" | sha256sum --check --status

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

echo "[w512-support] queued behind $DEPENDENCY"
while [[ ! -s "$DEPENDENCY/COMPLETE" ]]; do
  if [[ -s "$DEPENDENCY/FAILED" ]]; then
    echo "[w512-support] dependency failed: $DEPENDENCY" >&2
    exit 1
  fi
  sleep "$POLL_SECONDS"
done

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then idle_polls=$((idle_polls + 1)); else idle_polls=0; fi
  sleep 5
done

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled
export DRM_CODET5_MODEL_PATH="$CODET5_MODEL"
export HF_HOME="$BASE/cache/huggingface"
export HF_HUB_CACHE="$BASE/cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME"

contract_files=(
  finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py
  initialize_untrained_support_variants.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py
  configs/arch/drm_support_w512_c4.yaml
  configs/arch/drm_support_w512_c4_se128.yaml
  configs/arch/drm_support_w512_c4_codet5.yaml
  configs/cfg_local_arc1_easy_support_eval.yaml
  configs/cfg_local_arc1_easy_support_eval_se128.yaml
  configs/cfg_local_arc1_easy_support_eval_codet5.yaml
  scripts/queue_gh200_w512_support_codet5_arc1_12k.sh
)
contract_temporary="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_temporary"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_temporary" || {
    echo "[w512-support] immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_temporary"
else
  mv "$contract_temporary" "$RUN/source_contract.sha256"
fi

"$PY" - "$RUN/program_manifest.json" "$DATA" "$CODET5_MODEL" "$DEPENDENCY" "$STEPS" "$MICROBATCH" "$ACCUMULATION" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

path, data, model, dependency, steps, microbatch, accumulation = sys.argv[1:]
payload = {
    "format_version": 1,
    "experiment": "w512_c4_support_codet5_arc1easy24_12k",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"], text=True
    ).strip(),
    "dataset": str(Path(data).resolve()),
    "codet5_model": str(Path(model).resolve()),
    "dependency": str(Path(dependency).resolve()),
    "arms": ["control64", "se128", "codet5_frozen"],
    "steps": int(steps),
    "microbatch": int(microbatch),
    "gradient_accumulation": int(accumulation),
    "optimizer_batch": int(microbatch) * int(accumulation),
    "airv_views": 32,
    "scope": "same target-tuned ARC1 easy24 engineering subset",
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

SOURCE_ROOT="$RUN/sources_seed42"
if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[w512-support] incomplete source root: $SOURCE_ROOT" >&2
    exit 1
  fi
  "$PY" -u initialize_untrained_support_variants.py \
    --data-path "$DATA" \
    --output-root "$SOURCE_ROOT" \
    --seed 42 \
    --global-batch-size "$MICROBATCH" \
    --variant control64=cfg_local_arc1_easy_support_eval \
    --variant se128=cfg_local_arc1_easy_support_eval_se128 \
    --variant codet5_frozen=cfg_local_arc1_easy_support_eval_codet5
fi

update_summary() {
  "$PY" - "$RUN" "$STEPS" "$MICROBATCH" "$ACCUMULATION" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps, microbatch, accumulation = map(int, sys.argv[2:])
rows = []
for arm in ("control64", "se128", "codet5_frozen"):
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    metrics_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    if not report_path.is_file() or not metrics_path.is_file():
        continue
    report = json.loads(report_path.read_text(encoding="utf-8"))
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = evaluation["metrics"]
    rows.append({
        "arm": arm,
        "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
        "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
        "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
        "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
        "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
        "evaluation_seconds": evaluation["benchmark"]["evaluation_seconds"],
        "metrics_path": str(metrics_path),
    })
summary = {
    "format_version": 1,
    "status": "complete" if len(rows) == 3 else "running",
    "experiment": "w512_c4_support_codet5_arc1easy24_12k",
    "protocol": {
        "steps": steps,
        "microbatch": microbatch,
        "gradient_accumulation": accumulation,
        "optimizer_batch": microbatch * accumulation,
        "airv_views": 32,
        "target_tuned": True,
    },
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
  local source="$SOURCE_ROOT/$arm/step_0"
  local adapt="$RUN/checkpoints/$arm"
  local checkpoint="$adapt/step_${STEPS}"
  local result="$RUN/results/$arm"
  local metrics="$result/step_${STEPS}/metrics.json"
  mkdir -p "$adapt" "$result"

  if [[ ! -s "$checkpoint" ]]; then
    local resume_args=()
    [[ -s "$adapt/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[w512-support] train arm=$arm steps=$STEPS optimizer_batch=$((MICROBATCH * ACCUMULATION))"
    "$PY" -u finetune_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$source" \
      --data-path "$DATA" \
      --output-dir "$adapt" \
      --adapt-epochs 13000 \
      --max-steps "$STEPS" \
      --gradient-accumulation-steps "$ACCUMULATION" \
      --log-every 100 \
      --checkpoint-every 2000 \
      --recovery-keep 3 \
      --wandb-mode disabled \
      "${resume_args[@]}" \
      "global_batch_size=$MICROBATCH"
  fi

  if [[ ! -s "$metrics" ]]; then
    echo "[w512-support] evaluate arm=$arm AIRV-32"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$checkpoint" \
      --output-dir "$result" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]"
  fi
  printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/$arm.COMPLETE"
  update_summary
}

for arm in "${ARMS[@]}"; do run_arm "$arm"; done
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/COMPLETE"
echo "[w512-support] complete: $RUN"
