#!/usr/bin/env bash
set -Eeuo pipefail

# Matched first-stage screen for optimizer-time/cycle-time weight perturbation
# and focal loss.  Every arm starts from the immutable W1280 step-1.6M source,
# consumes the same 56k nominal examples, and is evaluated both cleanly and
# (where meaningful) with a fixed inference-time parameter-noise draw.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_perturb_focal_screen_20260813_v4}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
STEPS="${DRM_TTT_STEPS:-1750}"
BATCH="${DRM_TTT_BATCH:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH:-128}"
SEED="${DRM_TTT_SEED:-0}"

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -d "$TRAIN_DATA"
test -d "$SUITES/aug8"
mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

code_files=(
  models/losses.py models/layers.py models/inference_perturbations.py
  models/recursive_reasoning/rm.py pretrain.py finetune_checkpoint.py
  evaluate_checkpoint.py
)
if test -s "$RUN/code.sha256"; then
  sha256sum -c "$RUN/code.sha256"
else
  sha256sum "${code_files[@]}" > "$RUN/code.sha256"
fi

verify_code() {
  sha256sum -c "$RUN/code.sha256" >/dev/null
}

arms=(control noise_half noise_three_quarter noise_cycle1 noise_cycle2 focal_full focal1_final_quarter focal2_final_quarter)

train_arm() {
  local arm="$1"
  local out="$RUN/$arm/checkpoints"
  shift
  verify_code
  mkdir -p "$out"
  if test -s "$out/step_$STEPS"; then
    echo "[$(date -Is)] $arm training already complete"
    return
  fi
  echo "[$(date -Is)] training $arm steps=$STEPS examples=$((STEPS * BATCH))"
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
    --output-dir "$out" --adapt-epochs "$STEPS" --max-steps "$STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
    --ema-snapshot-steps "$STEPS" --ema-rate 0.999 --wandb-mode disabled \
    global_batch_size="$BATCH" seed="$SEED" optimizer=adam_atan2 lr=6e-5 \
    lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
    "$@"
}

eval_arm() {
  local arm="$1" mode="$2"
  local checkpoint="$RUN/$arm/checkpoints/step_$STEPS"
  local out="$RUN/$arm/$mode/airv8" noise_args=()
  verify_code
  test -s "$out/step_$STEPS/metrics.json" && return
  mkdir -p "$out"
  if test "$mode" = noisy; then
    noise_args=(--parameter-noise-relative-std 0.001 --parameter-noise-seed 20260803)
  fi
  echo "[$(date -Is)] evaluating $arm mode=$mode AIRV-8"
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" \
    --output-dir "$out" --step "$STEPS" "${noise_args[@]}" \
    global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug8]" \
    "data_paths_test=[$SUITES/aug8]" eval_seed=20260803 \
    'evaluators.0.pass_Ks=[1,2,5,8]'
}

for arm in "${arms[@]}"; do
  case "$arm" in
    control)
      train_arm "$arm"
      ;;
    noise_half)
      train_arm "$arm" \
        ++arch.training_recurrent_weight_noise_relative_std=0.001 \
        ++arch.training_recurrent_weight_noise_warmup_steps=100 \
        ++arch.training_recurrent_weight_noise_anneal_start_step=100 \
        ++arch.training_recurrent_weight_noise_anneal_end_step=875
      ;;
    noise_three_quarter)
      train_arm "$arm" \
        ++arch.training_recurrent_weight_noise_relative_std=0.001 \
        ++arch.training_recurrent_weight_noise_warmup_steps=100 \
        ++arch.training_recurrent_weight_noise_anneal_start_step=100 \
        ++arch.training_recurrent_weight_noise_anneal_end_step=1313
      ;;
    noise_cycle1|noise_cycle2)
      cycles=1; test "$arm" = noise_cycle2 && cycles=2
      train_arm "$arm" \
        ++arch.training_recurrent_weight_noise_relative_std=0.001 \
        ++arch.training_recurrent_weight_noise_warmup_steps=100 \
        ++arch.training_recurrent_weight_noise_noisy_think_cycles="$cycles"
      ;;
    focal_full)
      train_arm "$arm" ++arch.focal_loss_gamma=2.0 \
        ++arch.focal_loss_start_step=0 ++arch.focal_loss_ramp_steps=0
      ;;
    focal1_final_quarter|focal2_final_quarter)
      gamma=1.0; test "$arm" = focal2_final_quarter && gamma=2.0
      train_arm "$arm" ++arch.focal_loss_gamma="$gamma" \
        ++arch.focal_loss_start_step=1313 ++arch.focal_loss_ramp_steps=125
      ;;
  esac
  eval_arm "$arm" clean
  eval_arm "$arm" noisy
done

"$PY" - "$RUN" "$STEPS" "$BATCH" <<'PY'
import json, sys
from pathlib import Path

run, steps, batch = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rows = []
for arm_dir in sorted(p for p in run.iterdir() if (p / "checkpoints").is_dir()):
    report_path = arm_dir / "checkpoints" / "finetune_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    runtime = report.get("runtime_seconds", {})
    memory = report.get("memory", {})
    for mode in ("clean", "noisy"):
        path = arm_dir / mode / "airv8" / f"step_{steps}" / "metrics.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        metrics = result["metrics"]
        benchmark = result.get("benchmark", {})
        rows.append({
            "arm": arm_dir.name,
            "inference": mode,
            "pass@1": metrics["ARC/pass@1"],
            "pass@2": metrics["ARC/pass@2"],
            "pass@5": metrics["ARC/pass@5"],
            "pass@8": metrics["ARC/pass@8"],
            "dense_accuracy": metrics["all"]["accuracy"],
            "lm_loss": metrics["all"]["lm_loss"],
            "training_seconds": runtime.get("measured_training_window"),
            "training_examples_per_second": report.get("timing_window", {}).get("examples_per_second"),
            "training_peak_allocated_gib": memory.get("cuda_peak_allocated_gib"),
            "training_peak_reserved_gib": memory.get("cuda_peak_reserved_gib"),
            "evaluation_seconds": benchmark.get("evaluation_seconds"),
            "evaluation_peak_allocated_gib": benchmark.get("cuda_peak_allocated_gib"),
            "evaluation_peak_reserved_gib": benchmark.get("cuda_peak_reserved_gib"),
            "metrics_path": str(path),
        })
rows.sort(key=lambda x: (-x["pass@2"], -x["pass@1"], -x["pass@8"], -x["dense_accuracy"], x["arm"], x["inference"]))
payload = {
    "status": "complete",
    "protocol": {
        "checkpoint": "W1280 step 1.6M",
        "optimizer": "adam_atan2",
        "batch": batch,
        "steps": steps,
        "nominal_examples": batch * steps,
        "ema": 0.999,
        "selection": "submission-style pass@2, pass@1, pass@8, dense accuracy",
        "evaluation": "ARC2 holdout30 AIRV-8",
    },
    "rows": rows,
    "selected": rows[0] if rows else None,
}
(run / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY
touch "$RUN/COMPLETE"
echo "[$(date -Is)] perturbation/focal screen complete"
