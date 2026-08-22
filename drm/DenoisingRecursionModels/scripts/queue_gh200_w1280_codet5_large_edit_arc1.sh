#!/usr/bin/env bash
set -Eeuo pipefail

# Final interaction check: frozen pretrained CodeT5-large support encoder plus
# the zero-gated observed-support edit prior on the exact W1280 source used by
# the preceding large-encoder comparison.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_edit_20260816}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_1600000}"
DATA="${DRM_DATA_PATH:-$BASE/data/arc1_easy24_aug32_codet5_20260815}"
MODEL="${DRM_CODET5_LARGE_MODEL_PATH:-$BASE/models/codet5_large_20260815}"
DEPENDENCY="${DRM_DEPENDENCY:-$BASE/runs/drm_w1280_large_support_encoders_arc1easy24_20260815}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_codet5_large_edit_arc1easy24_20260816}"
CONFIG="cfg_local_arc1_easy_support_w1280_edit_codet5_large_residual_eval"
STEPS="${DRM_TTT_MAX_STEPS:-3500}"
BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$(date --iso-8601=seconds) dependency=$DEPENDENCY" >"$RUN/QUEUED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

while [[ ! -s "$DEPENDENCY/COMPLETE" ]]; do
  [[ ! -s "$DEPENDENCY/FAILED" ]] || {
    echo "dependency failed: $DEPENDENCY" >&2
    exit 1
  }
  sleep 30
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
export USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$BASE/cache/huggingface"

model_weights=("$MODEL"/*.safetensors "$MODEL"/pytorch_model*.bin)
for path in \
  "$SOURCE" "$DATA/train/dataset.json" "$MODEL/config.json" \
  "$MODEL/tokenizer.json"; do
  [[ -s "$path" ]] || { echo "missing required artifact: $path" >&2; exit 1; }
done
weight_count=0
for path in "${model_weights[@]}"; do
  [[ -s "$path" ]] && weight_count=$((weight_count + 1))
done
(( weight_count > 0 )) || { echo "model has no supported weight files: $MODEL" >&2; exit 1; }

contract_files=(
  pretrain.py finetune_checkpoint.py evaluate_checkpoint.py
  initialize_codet5_residual_from_checkpoint.py models/codet5_support.py
  models/dense_priors.py models/recursive_reasoning/rm.py
  configs/arch/drm_support_w1280_c4.yaml
  configs/arch/drm_support_w1280_c4_codet5_residual.yaml
  configs/arch/drm_support_w1280_c4_codet5_large_residual.yaml
  configs/arch/drm_support_w1280_c4_edit_codet5_large_residual.yaml
  configs/cfg_local_arc1_easy_support_w1280_edit_codet5_large_residual_eval.yaml
  scripts/queue_gh200_w1280_codet5_large_edit_arc1.sh
)
contract_temporary="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_temporary"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_temporary" || {
    echo "immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_temporary"
else
  mv "$contract_temporary" "$RUN/source_contract.sha256"
fi

"$PY" - "$RUN/program_manifest.json" "$SOURCE" "$DATA" "$MODEL" "$DEPENDENCY" "$STEPS" "$BATCH" "$EVAL_BATCH" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

path, source, data, model, dependency, steps, batch, eval_batch = sys.argv[1:]
def sha256(name: str) -> str:
    digest = hashlib.sha256()
    with open(name, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
payload = {
    "format_version": 1,
    "experiment": "w1280_codet5_large_plus_observed_edit_arc1easy24",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "source_checkpoint": str(Path(source).resolve()),
    "source_sha256": sha256(source),
    "dataset": str(Path(data).resolve()),
    "codet5_large_model": str(Path(model).resolve()),
    "codet5_large_weight_sha256s": {
        path.name: sha256(str(path))
        for path in sorted(Path(model).glob("*.safetensors"))
        + sorted(Path(model).glob("pytorch_model*.bin"))
    },
    "dependency": str(Path(dependency).resolve()),
    "ttt_steps": int(steps),
    "optimizer_batch": int(batch),
    "evaluation_batch": int(eval_batch),
    "airv_views": 32,
    "target_tuned": True,
    "initialization": {
        "w1280_weights": "byte-preserved from source",
        "codet5_large_weights": "pretrained and frozen",
        "support_projection": "exact zero output",
        "edit_prior_gate": "exact zero output",
    },
}
target = Path(path)
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if target.exists() and target.read_text(encoding="utf-8") != text:
    raise SystemExit("immutable program manifest changed")
if not target.exists():
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
print(text, end="")
PY

SOURCE_ROOT="$RUN/source"
if [[ ! -s "$SOURCE_ROOT/conversion_manifest.json" ]]; then
  [[ ! -e "$SOURCE_ROOT" ]] || { echo "incomplete source root: $SOURCE_ROOT" >&2; exit 1; }
  "$PY" -u initialize_codet5_residual_from_checkpoint.py \
    --source "$SOURCE" \
    --output-root "$SOURCE_ROOT" \
    --data-path "$DATA" \
    --config-name "$CONFIG" \
    --codet5-model-path "$MODEL" \
    --seed 42
fi

ADAPT="$RUN/checkpoints"
RESULTS="$RUN/results"
CHECKPOINT="$ADAPT/step_${STEPS}"
METRICS="$RESULTS/step_${STEPS}/metrics.json"
mkdir -p "$ADAPT" "$RESULTS"
if [[ ! -s "$CHECKPOINT" ]]; then
  resume_args=()
  [[ -s "$ADAPT/latest_training_state.json" ]] && resume_args+=(--resume)
  "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" \
    --checkpoint "$SOURCE_ROOT/step_1600000" \
    --data-path "$DATA" \
    --output-dir "$ADAPT" \
    --adapt-epochs "$STEPS" --max-steps "$STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps 2500 "$STEPS" --ema-rate 0.999 \
    --wandb-mode disabled "${resume_args[@]}" \
    "arch.support_codet5_model_path=$MODEL" \
    global_batch_size="$BATCH" seed=0 optimizer=adam_atan2 \
    lr=6e-5 lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

if [[ ! -s "$METRICS" ]]; then
  "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$RESULTS" --step "$STEPS" \
    "arch.support_codet5_model_path=$MODEL" \
    global_batch_size="$EVAL_BATCH" \
    "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed=20260815
fi

"$PY" - "$RUN/summary.json" "$METRICS" "$ADAPT/finetune_report.json" "$SOURCE_ROOT/conversion_manifest.json" <<'PY'
import json
import os
from pathlib import Path
import sys

target, metrics_path, report_path, conversion_path = map(Path, sys.argv[1:])
evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
report = json.loads(report_path.read_text(encoding="utf-8"))
conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
metrics = evaluation["metrics"]
payload = {
    "format_version": 1,
    "status": "complete",
    "arm": "codet5_large_plus_observed_edit",
    "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
    "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
    "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
    "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
    "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
    "cell_accuracy": metrics["all"]["accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
    "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "evaluation_seconds": evaluation["benchmark"]["evaluation_seconds"],
    "conversion": conversion,
    "metrics_path": str(metrics_path),
}
temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, target)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[large-edit] complete summary=$RUN/summary.json"
