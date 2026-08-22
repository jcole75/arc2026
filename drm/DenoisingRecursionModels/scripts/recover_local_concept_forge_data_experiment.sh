#!/usr/bin/env bash
set -Eeuo pipefail

# Recover the intact 3,500-step Forge checkpoint after the original batch-64
# CodeT5 evaluation OOM, then continue the untouched NVARC and 50/50 arms from
# an immutable source snapshot matching the original contract hashes.

BASE="${DRM_EXTERNAL_BASE:-/media/jcole75/8T}"
RUN="${DRM_RUN_ROOT:-$BASE/arc2026-runs/drm_w1280_codet5_concept_forge_data_20260815_attempt3_b16x2}"
ROOT="${DRM_RECOVERY_SOURCE_ROOT:-$RUN/recovery_source_snapshot}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
DATA="${DRM_EXPERIMENT_DATA:-$BASE/arc2026-data/drm/concept_forge_data_experiment_20260815}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/arc2026-data/drm/arc2_holdout30_aug32}"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/root-model-archive/2026-08-08/home-jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
VARIANT="$RUN/source_variant/step_1600000"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval
STEPS=3500
BATCH=16
GRAD_ACCUM=2
EVAL_BATCH="${DRM_EVAL_BATCH:-16}"
SEED=20260815

test -x "$PY"
test -s "$RUN/source_contract.sha256"
test -s "$RUN/checkpoints/forge/step_3500"
test -s "$RUN/probes/forge/step_3500/metrics.json"
test -s "$CODET5/model.safetensors"
test -s "$EVAL_DATA/test/dataset.json"

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "local GPU is busy: $busy" >&2; exit 1; }

exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/recovery.log") 2>&1
rm -f "$RUN/RECOVERY_FAILED" "$RUN/RECOVERY_COMPLETE"

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/RECOVERY_FAILED"
  exit "$status"
}
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DRM_CODET5_MODEL_PATH="$CODET5"
export HF_HOME="$BASE/arc2026-cache/huggingface"

"$PY" - "$RUN/source_contract.sha256" "$ROOT" <<'PY'
import hashlib
from pathlib import Path
import sys

contract, root = map(Path, sys.argv[1:])
required = {
    "finetune_checkpoint.py",
    "evaluate_checkpoint.py",
    "pretrain.py",
    "puzzle_dataset.py",
    "drm_optimizers.py",
    "models/recursive_reasoning/rm.py",
    "models/codet5_support.py",
    "models/losses.py",
    "configs/arch/drm_support_w1280_c4.yaml",
    "configs/arch/drm_support_w1280_c4_codet5_residual.yaml",
    "configs/cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval.yaml",
}
expected = {}
for line in contract.read_text(encoding="utf-8").splitlines():
    digest, name = line.split(maxsplit=1)
    expected[name] = digest
if not required.issubset(expected):
    raise SystemExit(f"source contract lacks files: {sorted(required - set(expected))}")
for name in sorted(required):
    path = root / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected[name]:
        raise SystemExit(f"recovery source mismatch: {name}")
print(f"validated {len(required)} original source-contract files")
PY

"$PY" - "$RUN/evaluation_recovery_manifest.json" "$ROOT" "$EVAL_BATCH" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import time

output, source = map(Path, sys.argv[1:3])
evaluation_batch = int(sys.argv[3])
payload = {
    "format_version": 1,
    "status": "running",
    "failed_stage": "forge ARC2-holdout evaluation",
    "initial_evaluation_batch": 64,
    "failure": "CUDA OOM requesting 14.65 GiB in CodeT5 self-attention",
    "forge_training_checkpoint_intact": True,
    "recovery_evaluation_batch": evaluation_batch,
    "training_microbatch": 16,
    "training_gradient_accumulation": 2,
    "optimizer_batch": 32,
    "source_snapshot": str(source),
    "source_contract_sha256": hashlib.sha256(
        (output.parent / "source_contract.sha256").read_bytes()
    ).hexdigest(),
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(text, encoding="utf-8")
os.replace(temporary, output)
print(text, end="")
PY
printf '%s\n' 'CUDA OOM during forge ARC2 evaluation at batch 64; checkpoint step_3500 intact' \
  >"$RUN/FAILED.initial_forge_arc2_eval_batch64_oom.20260815T230516Z"

evaluate_arm() {
  local arm="$1" checkpoint="$2" step="$3"
  local result_root="$RUN/results/$arm"
  local metrics="$result_root/step_${step}/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$result_root" --step "$step" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$SEED"
  fi
}

evaluate_probe() {
  local arm="$1" checkpoint="$2"
  local result_root="$RUN/probes/$arm"
  local metrics="$result_root/step_${STEPS}/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$result_root" --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$DATA/${arm}_probe]" \
      "data_paths_test=[$DATA/${arm}_probe]" eval_seed="$SEED"
  fi
}

evaluate_arm forge "$RUN/checkpoints/forge/step_3500" 3500

for arm in nvarc forge_nvarc_50_50; do
  checkpoint_root="$RUN/checkpoints/$arm"
  checkpoint="$checkpoint_root/step_$STEPS"
  if [[ ! -s "$checkpoint" ]]; then
    resume_args=()
    [[ -s "$checkpoint_root/latest_training_state.json" ]] && resume_args+=(--resume)
    "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$VARIANT" \
      --data-path "$DATA/$arm" --output-dir "$checkpoint_root" \
      --adapt-epochs "$STEPS" --max-steps "$STEPS" \
      --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps 2500 "$STEPS" --ema-rate 0.999 \
      --wandb-mode disabled --gradient-accumulation-steps "$GRAD_ACCUM" \
      "${resume_args[@]}" global_batch_size="$BATCH" seed=0 \
      optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500 lr_min_ratio=0.1 \
      weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
  fi
  evaluate_probe "$arm" "$checkpoint"
  evaluate_arm "$arm" "$checkpoint" "$STEPS"
done

"$PY" - "$RUN" "$STEPS" "$EVAL_BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
evaluation_batch = int(sys.argv[3])
rows = []
for arm in ("source_unmodified", "forge", "nvarc", "forge_nvarc_50_50"):
    step = 1600000 if arm == "source_unmodified" else steps
    metrics_path = root / "results" / arm / f"step_{step}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    group = "ARC/arc2_holdout30"
    row = {
        "arm": arm,
        **{f"pass_at_{k}": metrics[f"{group}/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(metrics_path),
    }
    if arm != "source_unmodified":
        report = json.loads((root / "checkpoints" / arm / "finetune_report.json").read_text())
        row["training_seconds"] = report["runtime_seconds"]["training_loop_including_interval_saves"]
        probe_metrics = json.loads(
            (root / "probes" / arm / f"step_{steps}" / "metrics.json").read_text()
        )["metrics"]
        row["probe_pass_at_1"] = probe_metrics.get(
            "ARC/pass@1", probe_metrics.get("all", {}).get("exact_accuracy")
        )
        row["probe_cell_accuracy"] = probe_metrics["all"]["accuracy"]
        row["probe_lm_loss"] = probe_metrics["all"]["lm_loss"]
    rows.append(row)
summary = {
    "format_version": 1,
    "status": "complete",
    "scope": "fixed ARC-2 holdout30 post-run scoring",
    "query_labels_used_for_training_or_selection": False,
    "evaluation_recovery_batch": evaluation_batch,
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

"$PY" - "$RUN/evaluation_recovery_manifest.json" <<'PY'
import json
import os
from pathlib import Path
import sys
import time
path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["status"] = "complete"
payload["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY
printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[concept-forge-recovery] complete summary=$RUN/summary.json"
