#!/usr/bin/env bash
set -Eeuo pipefail

# Fixed-C4 2x2 factorial on ARC-1 easy24:
#   edit prior off/on x frozen CodeT5-small residual off/on.
# Every treatment is a zero-start, function-preserving fork of the same
# general W1280 step-1.6M checkpoint. Training/evaluation match the local
# 3,500-step Adam-Atan2 + AIRV-32 protocol.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_20260815}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_1600000}"
SOURCE_SHA256="d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
DATA="${DRM_DATA_PATH:-$BASE/data/arc1_easy24_aug32_codet5_20260815}"
CODET5_MODEL="${DRM_CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_codet5_edit_factorial_arc1easy24_20260815}"
STEPS="${DRM_TTT_MAX_STEPS:-3500}"
BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"

declare -A CONFIG=(
  [control]=cfg_local_arc1_easy_support_w1280_halt_detached_eval
  [codet5_residual]=cfg_local_arc1_easy_support_w1280_codet5_residual_eval
  [edit]=cfg_local_arc1_easy_support_w1280_edit_observed_only_eval
  [edit_codet5]=cfg_local_arc1_easy_support_w1280_edit_codet5_residual_eval
)
declare -A VARIANT=(
  [codet5_residual]=w1280_codet5_zero_residual
  [edit]=w1280_edit_observed_only_zero_gate
  [edit_codet5]=w1280_edit_codet5_zero_residuals
)
ARMS=(codet5_residual control edit_codet5 edit)

test -x "$PY"
test -s "$SOURCE"
test -s "$DATA/train/dataset.json"
test -s "$DATA/test/dataset.json"
test -s "$CODET5_MODEL/model.safetensors"
test -s "$CODET5_MODEL/tokenizer.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum --check --status
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5_MODEL/model.safetensors" | sha256sum --check --status

busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$busy_processes" ]]; then
  echo "[gh200-factorial] refusing busy GPU: $busy_processes" >&2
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
export HF_HOME="$BASE/cache/huggingface"
export HF_HUB_CACHE="$BASE/cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"
export WANDB_DIR="$BASE/cache/wandb"
export DRM_CODET5_MODEL_PATH="$CODET5_MODEL"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
  "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR"

contract_files=(
  finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py
  initialize_support_variant_from_checkpoint.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py
  models/dense_priors.py models/losses.py
  configs/arch/drm_support_w1280_c4.yaml
  configs/arch/drm_support_w1280_c4_codet5_residual.yaml
  configs/arch/drm_support_w1280_c4_edit_observed_only.yaml
  configs/arch/drm_support_w1280_c4_edit_codet5_residual.yaml
  configs/cfg_local_arc1_easy_support_w1280_halt_detached_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_codet5_residual_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_edit_observed_only_eval.yaml
  configs/cfg_local_arc1_easy_support_w1280_edit_codet5_residual_eval.yaml
  scripts/run_gh200_w1280_codet5_edit_factorial_arc1.sh
)
contract_temporary="$(mktemp "$RUN/source_contract.sha256.tmp.XXXXXX")"
sha256sum "${contract_files[@]}" >"$contract_temporary"
if [[ -s "$RUN/source_contract.sha256" ]]; then
  cmp --silent "$RUN/source_contract.sha256" "$contract_temporary" || {
    echo "[gh200-factorial] immutable source contract changed" >&2
    exit 1
  }
  rm -f "$contract_temporary"
else
  mv "$contract_temporary" "$RUN/source_contract.sha256"
fi

"$PY" - "$RUN/program_manifest.json" "$SOURCE" "$SOURCE_SHA256" \
  "$DATA" "$CODET5_MODEL" "$CODET5_SHA256" "$STEPS" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

path, source, source_sha, data, codet5, codet5_sha, steps, batch = sys.argv[1:]
payload = {
    "format_version": 1,
    "experiment": "w1280_fixedc4_edit_x_codet5_arc1easy24",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip(),
    "source_checkpoint": str(Path(source).resolve()),
    "source_sha256": source_sha,
    "data_path": str(Path(data).resolve()),
    "codet5_model_path": str(Path(codet5).resolve()),
    "codet5_model_sha256": codet5_sha,
    "arms": ["control", "codet5_residual", "edit", "edit_codet5"],
    "ttt_steps": int(steps),
    "optimizer_batch": int(batch),
    "airv_views": 32,
    "eval_seed": 20260815,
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

initialize_variant() {
  local arm="$1"
  local root="$RUN/sources/$arm"
  if [[ -s "$root/initialization_manifest.json" ]]; then
    return
  fi
  if [[ -e "$root" ]]; then
    echo "[gh200-factorial] incomplete source root: $root" >&2
    return 1
  fi
  "$PY" -u initialize_support_variant_from_checkpoint.py \
    --source-checkpoint "$SOURCE" \
    --data-path "$DATA" \
    --output-dir "$root" \
    --config-name "${CONFIG[$arm]}" \
    --variant-name "${VARIANT[$arm]}" \
    --global-batch-size "$BATCH" \
    --allow-pretrained \
    --seed 42
}

initialize_variant codet5_residual
initialize_variant edit
initialize_variant edit_codet5

"$PY" - "$SOURCE" "$RUN/sources" <<'PY'
from pathlib import Path
import sys
import torch

source_path = Path(sys.argv[1])
sources = Path(sys.argv[2])
source = torch.load(source_path, map_location="cpu", weights_only=False)["model_state_dict"]

def canonical(name):
    for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name

source = {canonical(name): value for name, value in source.items()}
for arm in ("codet5_residual", "edit", "edit_codet5"):
    checkpoint = sources / arm / "step_1600000"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    target = {canonical(name): value for name, value in payload["model_state_dict"].items()}
    assert set(source).issubset(target), arm
    assert all(torch.equal(value, target[name]) for name, value in source.items()), arm
    if "codet5" in arm:
        keys = [name for name in target if name.endswith("support_codet5_encoder.project.3.weight") or name.endswith("support_codet5_encoder.project.3.bias")]
        assert len(keys) == 2 and all(torch.count_nonzero(target[name]) == 0 for name in keys), (arm, keys)
    if "edit" in arm:
        keys = [name for name in target if "support_edit_logit_prior.gate_" in name]
        assert len(keys) == 2 and all(torch.count_nonzero(target[name]) == 0 for name in keys), (arm, keys)
print("validated exact source preservation and zero-start treatment gates")
PY

update_summary() {
  "$PY" - "$RUN" "$STEPS" "$SOURCE" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
source = str(Path(sys.argv[3]).resolve())
batch = int(sys.argv[4])
rows = []
for arm in ("control", "codet5_residual", "edit", "edit_codet5"):
    metrics_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    if not metrics_path.is_file() or not report_path.is_file():
        continue
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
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
    "status": "complete" if len(rows) == 4 else "running",
    "experiment": "w1280_fixedc4_edit_x_codet5_arc1easy24",
    "source_checkpoint": source,
    "protocol": {"ttt_steps": steps, "optimizer_batch": batch, "airv_views": 32, "eval_seed": 20260815},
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
  local source="$SOURCE"
  [[ "$arm" == control ]] || source="$RUN/sources/$arm/step_1600000"
  local adapt="$RUN/checkpoints/$arm"
  local results="$RUN/results/$arm"
  local checkpoint="$adapt/step_${STEPS}"
  local metrics="$results/step_${STEPS}/metrics.json"
  mkdir -p "$adapt" "$results"

  if [[ ! -s "$checkpoint" ]]; then
    local resume_args=()
    [[ -s "$adapt/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[gh200-factorial] train arm=$arm steps=$STEPS batch=$BATCH resume=${#resume_args[@]}"
    "$PY" -u finetune_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$source" \
      --data-path "$DATA" \
      --output-dir "$adapt" \
      --adapt-epochs "$STEPS" \
      --max-steps "$STEPS" \
      --log-every 25 \
      --checkpoint-every 500 \
      --recovery-keep 3 \
      --ema-snapshot-steps 2500 "$STEPS" \
      --ema-rate 0.999 \
      --wandb-mode disabled \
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

  if [[ ! -s "$metrics" ]]; then
    echo "[gh200-factorial] evaluate arm=$arm AIRV-32 batch=$EVAL_BATCH"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$checkpoint" \
      --output-dir "$results" \
      --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" \
      eval_seed=20260815
  fi
  update_summary
}

for arm in "${ARMS[@]}"; do
  run_arm "$arm"
done

"$PY" - "$RUN/summary.json" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "complete" or len(payload.get("rows", [])) != 4:
    raise SystemExit("factorial summary is incomplete")
PY
printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[gh200-factorial] complete summary=$RUN/summary.json"
