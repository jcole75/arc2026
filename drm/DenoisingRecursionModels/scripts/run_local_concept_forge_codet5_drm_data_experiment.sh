#!/usr/bin/env bash
set -Eeuo pipefail

# Matched-data experiment on the local RTX 3090. The architecture and optimizer
# are frozen from the strongest exact-coverage ARC1 support-conditioning arm;
# only the source corpus changes.

BASE="${DRM_EXTERNAL_BASE:-/media/jcole75/8T}"
ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/arc2026-models/drm/w1280_step1600000_20260815/step_1600000}"
SOURCE_SHA256="d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/root-model-archive/2026-08-08/home-jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
FORGE="${ARC_CONCEPT_FORGE_ROOT:-$BASE/arc2026-data/arc-concept-forge}"
NVARC="${NVARC_TASKS_PATH:-$BASE/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced/tasks/components/nvarc_training.jsonl.gz}"
DATA="${DRM_EXPERIMENT_DATA:-$BASE/arc2026-data/drm/concept_forge_data_experiment_20260815}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/arc2026-data/drm/arc2_holdout30_aug32}"
RUN="${DRM_RUN_ROOT:-$BASE/arc2026-runs/drm_w1280_codet5_concept_forge_data_20260815}"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval"
STEPS="${DRM_TRAIN_STEPS:-3500}"
BATCH="${DRM_TRAIN_BATCH_SIZE:-32}"
GRAD_ACCUM="${DRM_GRADIENT_ACCUMULATION_STEPS:-1}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-64}"
PROBE_BATCH="${DRM_PROBE_BATCH_SIZE:-16}"
SEED="${DRM_EXPERIMENT_SEED:-20260815}"
SUPPORT_PAIRS="${DRM_SUPPORT_PAIRS:-32768}"
ARMS=(forge nvarc forge_nvarc_50_50)

test -x "$PY"
test -s "$SOURCE"
test -s "$CODET5/model.safetensors"
test -s "$CODET5/tokenizer.json"
test -s "$FORGE/train_safe/manifest.json"
test -s "$FORGE/train_safe/tasks.jsonl"
test -s "$FORGE/train_safe/metadata.jsonl"
test -s "$NVARC"
test -s "$EVAL_DATA/train/dataset.json"
test -s "$EVAL_DATA/test/dataset.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum --check --status
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5/model.safetensors" | sha256sum --check --status

busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$busy_processes" ]]; then
  echo "[concept-forge] refusing busy local GPU: $busy_processes" >&2
  exit 1
fi

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
export HF_HOME="$BASE/arc2026-cache/huggingface"
export HF_HUB_CACHE="$BASE/arc2026-cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/arc2026-cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/arc2026-cache/huggingface/transformers"
export TORCH_HOME="$BASE/arc2026-cache/torch"
export WANDB_DIR="$BASE/arc2026-cache/wandb"
export DRM_CODET5_MODEL_PATH="$CODET5"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR"

contract_files=(
  finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py
  initialize_support_variant_from_checkpoint.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py
  configs/arch/drm_support_w1280_c4.yaml
  configs/arch/drm_support_w1280_c4_codet5_residual.yaml
  configs/cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval.yaml
  scripts/build_concept_forge_data_experiment.py
  scripts/run_local_concept_forge_codet5_drm_data_experiment.sh
)
contract_tmp="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_tmp"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_tmp" || {
    echo "[concept-forge] immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_tmp"
else
  mv "$contract_tmp" "$RUN/source_contract.sha256"
fi

if [[ ! -s "$DATA/experiment_dataset_manifest.json" ]]; then
  echo "[concept-forge] building matched datasets"
  "$PY" -u scripts/build_concept_forge_data_experiment.py \
    --forge-root "$FORGE" \
    --nvarc-jsonl-gz "$NVARC" \
    --output-root "$DATA" \
    --support-pairs "$SUPPORT_PAIRS" \
    --seed "$SEED"
fi

"$PY" - "$RUN/program_manifest.json" "$SOURCE" "$CODET5" "$DATA" "$EVAL_DATA" "$STEPS" "$BATCH" "$GRAD_ACCUM" "$EVAL_BATCH" "$PROBE_BATCH" "$SEED" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

path, source, codet5, data, evaluation, steps, batch, grad_accum, eval_batch, probe_batch, seed = sys.argv[1:]
dataset_manifest = json.loads((Path(data) / "experiment_dataset_manifest.json").read_text())
payload = {
    "format_version": 1,
    "experiment": "w1280_codet5_residual_concept_forge_data_comparison",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"], text=True
    ).strip(),
    "source_checkpoint": str(Path(source).resolve()),
    "codet5_model": str(Path(codet5).resolve()),
    "dataset_root": str(Path(data).resolve()),
    "dataset_manifest": dataset_manifest,
    "evaluation_dataset": str(Path(evaluation).resolve()),
    "evaluation_scope": "fixed ARC-2 holdout30; labels used only for post-run scoring",
    "architecture": "W1280 fixed-C4 DRM plus frozen CodeT5-small zero-start support residual",
    "arms": ["source_unmodified", "forge", "nvarc", "forge_nvarc_50_50"],
    "training": {
        "steps": int(steps), "microbatch_size": int(batch),
        "gradient_accumulation_steps": int(grad_accum),
        "optimizer_batch_size": int(batch) * int(grad_accum), "optimizer": "adam_atan2",
        "learning_rate": 6e-5, "warmup_steps": 500, "weight_decay": 0.1,
    },
    "evaluation": {
        "airv_views": 32, "holdout_batch_size": int(eval_batch),
        "in_domain_probe_batch_size": int(probe_batch), "seed": int(seed),
    },
    "query_labels_used_for_training_or_selection": False,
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

VARIANT="$RUN/source_variant"
if [[ ! -s "$VARIANT/initialization_manifest.json" ]]; then
  "$PY" -u initialize_support_variant_from_checkpoint.py \
    --source-checkpoint "$SOURCE" \
    --data-path "$DATA/forge" \
    --output-dir "$VARIANT" \
    --config-name "$CONFIG" \
    --variant-name w1280_codet5_zero_residual_concept_forge_data \
    --global-batch-size "$BATCH" \
    --allow-pretrained \
    --seed 42
fi
VARIANT_CHECKPOINT="$VARIANT/step_1600000"

evaluate_arm() {
  local arm="$1"
  local checkpoint="$2"
  local step="$3"
  local result_root="$RUN/results/$arm"
  local metrics="$result_root/step_${step}/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    echo "[concept-forge] holdout evaluation arm=$arm AIRV-32"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$result_root" \
      --step "$step" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$SEED"
  fi
}

evaluate_probe() {
  local arm="$1"
  local checkpoint="$2"
  local step="$3"
  local probe="$DATA/${arm}_probe"
  local result_root="$RUN/probes/$arm"
  local metrics="$result_root/step_${step}/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    echo "[concept-forge] in-domain 64-task probe arm=$arm"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$result_root" \
      --step "$step" \
      global_batch_size="$PROBE_BATCH" \
      "data_paths=[$probe]" \
      "data_paths_test=[$probe]" \
      eval_seed="$SEED"
  fi
}

evaluate_arm source_unmodified "$VARIANT_CHECKPOINT" 1600000

for arm in "${ARMS[@]}"; do
  checkpoint_root="$RUN/checkpoints/$arm"
  checkpoint="$checkpoint_root/step_${STEPS}"
  if [[ ! -s "$checkpoint" ]]; then
    resume_args=()
    [[ -s "$checkpoint_root/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[concept-forge] train arm=$arm steps=$STEPS batch=$BATCH resume=${#resume_args[@]}"
    "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$VARIANT_CHECKPOINT" \
      --data-path "$DATA/$arm" \
      --output-dir "$checkpoint_root" \
      --adapt-epochs "$STEPS" \
      --max-steps "$STEPS" \
      --log-every 25 \
      --checkpoint-every 500 \
      --recovery-keep 3 \
      --ema-snapshot-steps 2500 "$STEPS" \
      --ema-rate 0.999 \
      --wandb-mode disabled \
      --gradient-accumulation-steps "$GRAD_ACCUM" \
      "${resume_args[@]}" \
      global_batch_size="$BATCH" \
      seed=0 \
      optimizer=adam_atan2 \
      lr=6e-5 \
      lr_warmup_steps=500 \
      lr_min_ratio=0.1 \
      weight_decay=0.1 \
      support_aux_loss=none \
      support_aux_weight=0.0 \
      augment_train=true \
      augment_dihedral=true \
      augment_color=true \
      augment_translate=true
  fi
  evaluate_probe "$arm" "$checkpoint" "$STEPS"
  evaluate_arm "$arm" "$checkpoint" "$STEPS"
done

"$PY" - "$RUN" "$STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
rows = []
for arm in ("source_unmodified", "forge", "nvarc", "forge_nvarc_50_50"):
    step = 1600000 if arm == "source_unmodified" else steps
    payload = json.loads((root / "results" / arm / f"step_{step}" / "metrics.json").read_text())
    metrics = payload["metrics"]
    group = "ARC/arc2_holdout30"
    row = {
        "arm": arm,
        **{f"pass_at_{k}": metrics[f"{group}/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(root / "results" / arm / f"step_{step}" / "metrics.json"),
    }
    if arm != "source_unmodified":
        report = json.loads((root / "checkpoints" / arm / "finetune_report.json").read_text())
        row["training_seconds"] = report["runtime_seconds"]["training_loop_including_interval_saves"]
        probe = json.loads((root / "probes" / arm / f"step_{steps}" / "metrics.json").read_text())["metrics"]
        row["probe_pass_at_1"] = probe.get("ARC/pass@1", probe.get("all", {}).get("exact_accuracy"))
        row["probe_cell_accuracy"] = probe["all"]["accuracy"]
        row["probe_lm_loss"] = probe["all"]["lm_loss"]
    rows.append(row)
summary = {
    "format_version": 1,
    "status": "complete",
    "scope": "fixed ARC-2 holdout30 post-run scoring",
    "query_labels_used_for_training_or_selection": False,
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[concept-forge] complete summary=$RUN/summary.json"
