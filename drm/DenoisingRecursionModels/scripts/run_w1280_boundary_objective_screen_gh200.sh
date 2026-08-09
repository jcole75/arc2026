#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$REMOTE_BASE/checkpoints/drm_w1280_c4_long_2week_20260721/halt_detached_replay75k}"
SOURCE_STEP="${DRM_SOURCE_STEP:-325000}"
SOURCE="$SOURCE_ROOT/step_$SOURCE_STEP"
DATA_PATHS="${DRM_DATA_PATHS:-[$REMOTE_BASE/data/drm_pool_nvarc_v2_all_seed42,$REMOTE_BASE/data/drm_pool_arc_mega_8m_seed1039,$REMOTE_BASE/data/drm_pool_arc_gen_v2_all_seed2036]}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug0_seed626262}"
OUTPUT_ROOT="${DRM_OUTPUT_ROOT:-$REMOTE_BASE/runs/drm_w1280_boundary_objective_screen_20260726}"
CONFIG="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached}"
EVAL_CONFIG="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval}"
SCREEN_STEPS="${DRM_SCREEN_STEPS:-5000}"
TARGET_STEP=$((SOURCE_STEP + SCREEN_STEPS))
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-128}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-64}"
SEED="${DRM_SEED:-42}"
EVAL_SEED="${DRM_EVAL_SEED:-626262}"
EVAL_SEEDS="${DRM_EVAL_SEEDS:-626262 626263 626264}"
RESUME_STOP_STEP="${DRM_RESUME_STOP_STEP:-400000}"
RESUME_AFTER_SCREEN="${DRM_RESUME_AFTER_SCREEN:-1}"

mkdir -p "$OUTPUT_ROOT"
[[ -s "$SOURCE" && -s "$EVAL_DATA/eval_suite_manifest.json" ]]
cd "$ROOT_DIR"

run_arm() {
  local arm="$1" eos_weight="$2" pad_weight="$3"
  local arm_root="$OUTPUT_ROOT/$arm"
  local checkpoints="$arm_root/checkpoints"
  local final_checkpoint="$checkpoints/step_$TARGET_STEP"
  mkdir -p "$checkpoints"
  if [[ ! -s "$final_checkpoint" ]]; then
    echo "[$(date -Is)] training arm=$arm eos=$eos_weight pad=$pad_weight"
    WANDB_MODE=disabled PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_w1280_boundary_screen" \
      "$PYTHON_BIN" -m torch.distributed.run --nproc-per-node 1 \
        --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
        pretrain.py --config-name "$CONFIG" \
        "data_paths=$DATA_PATHS" "data_sampling_weights=[0.80,0.15,0.05]" \
        "data_seed_offset=$SOURCE_STEP" "global_batch_size=$TRAIN_BATCH" \
        "load_checkpoint=$SOURCE" "checkpoint_path=$checkpoints" \
        "run_name=drm_w1280_boundary_${arm}_from${SOURCE_STEP}" \
        "project_name=arc2026-drm-boundary-screen" \
        "resume_checkpoint_state=true" "max_steps=1600000" \
        "stop_after_steps=$TARGET_STEP" "checkpoint_interval_steps=$SCREEN_STEPS" \
        "checkpoint_keep=2" "seed=$SEED" \
        "+arch.eos_loss_weight=$eos_weight" \
        "+arch.pad_loss_weight=$pad_weight"
  fi

  for eval_seed in $EVAL_SEEDS; do
    local eval_root="$arm_root/eval_seed_$eval_seed"
    local metrics="$eval_root/step_$TARGET_STEP/metrics.json"
    if [[ ! -s "$metrics" ]]; then
      echo "[$(date -Is)] evaluating arm=$arm checkpoint=$TARGET_STEP seed=$eval_seed"
      PYTHONPATH="$ROOT_DIR" \
        TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_w1280_boundary_eval" \
        "$PYTHON_BIN" -u evaluate_checkpoint.py \
          --config-name "$EVAL_CONFIG" --checkpoint "$final_checkpoint" \
          --output-dir "$eval_root" --step "$TARGET_STEP" \
          "global_batch_size=$EVAL_BATCH" \
          "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
          "+data_sampling_weights=null" "eval_seed=$eval_seed" \
          "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
          "+arch.eos_loss_weight=$eos_weight" \
          "+arch.pad_loss_weight=$pad_weight"
      "$PYTHON_BIN" scripts/analyze_drm_zero_shot.py \
        --result-dir "$eval_root/step_$TARGET_STEP" \
        --data-dir "$EVAL_DATA" \
        --output "$eval_root/step_$TARGET_STEP/zero_shot_analysis.json"
    fi
  done
}

run_arm control 1.0 0.0
run_arm eos4 4.0 0.0
run_arm eos4_pad005 4.0 0.05

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$TARGET_STEP" $EVAL_SEEDS <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

root = Path(sys.argv[1])
step = int(sys.argv[2])
seeds = [int(value) for value in sys.argv[3:]]
rows = []
for arm in ("control", "eos4", "eos4_pad005"):
    repeats = [
        json.loads(
            (
                root
                / arm
                / f"eval_seed_{seed}"
                / f"step_{step}"
                / "zero_shot_analysis.json"
            ).read_text()
        )
        for seed in seeds
    ]
    def values(key):
        return [float(item[key]) for item in repeats]
    def metric_values(key):
        return [float(item["metrics"]["all"][key]) for item in repeats]
    pass1 = [
        float(item["metrics"]["ARC/arc2_holdout30/pass@1"])
        for item in repeats
    ]
    rows.append(
        {
            "arm": arm,
            "checkpoint_step": step,
            "eval_seeds": seeds,
            "pass1_mean": mean(pass1),
            "macro_cell_accuracy_mean": mean(metric_values("accuracy")),
            "macro_cell_accuracy_std": pstdev(metric_values("accuracy")),
            "raw_valid_token_accuracy_mean": mean(values("raw_valid_token_accuracy")),
            "raw_color_token_accuracy_mean": mean(values("raw_color_token_accuracy")),
            "target_eos_recall_mean": mean(values("target_eos_recall")),
            "target_eos_recall_std": pstdev(values("target_eos_recall")),
            "predicted_eos_precision_mean": mean(values("predicted_eos_precision")),
            "top1_shape_accuracy_mean": mean(values("top1_shape_accuracy")),
            "top1_shape_accuracy_std": pstdev(values("top1_shape_accuracy")),
            "top1_full_30x30_rate_mean": mean(values("top1_full_30x30_rate")),
            "top1_invalid_grid_rate_mean": mean(values("top1_invalid_grid_rate")),
        }
    )
(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))

control = next(row for row in rows if row["arm"] == "control")
for row in rows:
    row["content_eligible"] = (
        row["raw_color_token_accuracy_mean"]
        >= control["raw_color_token_accuracy_mean"] - 0.01
        and row["macro_cell_accuracy_mean"]
        >= control["macro_cell_accuracy_mean"] - 0.02
    )
eligible = [row for row in rows if row["content_eligible"]]
best = max(
    eligible,
    key=lambda row: (
        row["pass1_mean"],
        row["top1_shape_accuracy_mean"],
        row["target_eos_recall_mean"],
        row["raw_color_token_accuracy_mean"],
    ),
)
if (
    best["arm"] != "control"
    and best["pass1_mean"] <= control["pass1_mean"]
    and best["top1_shape_accuracy_mean"]
    < control["top1_shape_accuracy_mean"] + 0.04
):
    best = control
selection = {
    "selected_arm": best["arm"],
    "rule": (
        "Reject arms losing >1 point raw color accuracy or >2 points macro "
        "cell accuracy versus control; then rank pass@1, mean shape accuracy, "
        "EOS recall, and color accuracy. Require >=4 points shape gain to "
        "change objectives when exact accuracy is tied."
    ),
    "selected_metrics": best,
}
(root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
print(json.dumps(selection, indent=2))
PY

if [[ "$RESUME_AFTER_SCREEN" == "1" ]]; then
  selected_arm="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_arm"])' "$OUTPUT_ROOT/selection.json")"
  case "$selected_arm" in
    control) selected_eos=1.0; selected_pad=0.0 ;;
    eos4) selected_eos=4.0; selected_pad=0.0 ;;
    eos4_pad005) selected_eos=4.0; selected_pad=0.05 ;;
    *) echo "Unknown selected arm: $selected_arm" >&2; exit 1 ;;
  esac
  selected_checkpoints="$OUTPUT_ROOT/$selected_arm/checkpoints"
  selected_source="$selected_checkpoints/step_$TARGET_STEP"
  if [[ ! -s "$selected_checkpoints/step_$RESUME_STOP_STEP" ]]; then
    echo "[$(date -Is)] resuming selected arm=$selected_arm from=$TARGET_STEP to=$RESUME_STOP_STEP"
    source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
    WANDB_MODE="${WANDB_MODE:-online}" \
      WANDB_RUN_GROUP="drm_w1280_boundary_selected_20260726" \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_w1280_boundary_screen" \
      "$PYTHON_BIN" -m torch.distributed.run --nproc-per-node 1 \
        --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
        pretrain.py --config-name "$CONFIG" \
        "data_paths=$DATA_PATHS" "data_sampling_weights=[0.80,0.15,0.05]" \
        "data_seed_offset=$TARGET_STEP" "global_batch_size=$TRAIN_BATCH" \
        "load_checkpoint=$selected_source" \
        "checkpoint_path=$selected_checkpoints" \
        "run_name=drm_w1280_boundary_selected_${selected_arm}_from${TARGET_STEP}" \
        "project_name=arc2026-drm" "resume_checkpoint_state=true" \
        "max_steps=1600000" "stop_after_steps=$RESUME_STOP_STEP" \
        "checkpoint_interval_steps=25000" "checkpoint_keep=80" "seed=$SEED" \
        "+arch.eos_loss_weight=$selected_eos" \
        "+arch.pad_loss_weight=$selected_pad"
  fi
fi
