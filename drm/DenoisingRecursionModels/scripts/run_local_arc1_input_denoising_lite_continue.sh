#!/usr/bin/env bash
set -euo pipefail

# Continuation program for CJ-DRM-lite reconstruction-only:
#   1) resume arc1_easy24 arms from step 2k -> 4k, AIRV-32 eval
#   2) fresh 2k confirmation on disjoint arc1_easy_next24
#
# Promotion remains based on clean-input exact-match / cell accuracy at equal
# wall time, with no feedback residual yet.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control/step_0}"
EASY_DATA="${DRM_EASY_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
NEXT_DATA="${DRM_NEXT_DATA_PATH:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
BASE_2K_ID="${DRM_BASE_2K_ID:-local_arc1_easy_input_denoising_lite_ttt2k_airv32_seed42}"
BASE_2K_ADAPT="${DRM_BASE_2K_ADAPT:-$ROOT_DIR/checkpoints/$BASE_2K_ID}"
GROUP_4K_ID="${DRM_GROUP_4K_ID:-local_arc1_easy_input_denoising_lite_ttt4k_airv32_seed42}"
GROUP_4K_ROOT="${DRM_GROUP_4K_ROOT:-$ROOT_DIR/results/$GROUP_4K_ID}"
ADAPT_4K_ROOT="${DRM_ADAPT_4K_ROOT:-$ROOT_DIR/checkpoints/$GROUP_4K_ID}"
GROUP_NEXT_ID="${DRM_GROUP_NEXT_ID:-local_arc1_easy_next_input_denoising_lite_ttt2k_airv32_seed42}"
GROUP_NEXT_ROOT="${DRM_GROUP_NEXT_ROOT:-$ROOT_DIR/results/$GROUP_NEXT_ID}"
ADAPT_NEXT_ROOT="${DRM_ADAPT_NEXT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_NEXT_ID}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
CONTROL_CONFIG="${DRM_CONTROL_CONFIG:-cfg_local_arc1_easy_support_eval}"
TREATMENT_CONFIG="${DRM_TREATMENT_CONFIG:-cfg_local_arc1_easy_support_eval_input_denoising_lite}"
NEXT_CONTROL_CONFIG="${DRM_NEXT_CONTROL_CONFIG:-cfg_local_arc1_easy_next_support_eval}"
NEXT_TREATMENT_CONFIG="${DRM_NEXT_TREATMENT_CONFIG:-cfg_local_arc1_easy_next_support_eval_input_denoising_lite}"

mkdir -p "$GROUP_4K_ROOT" "$ADAPT_4K_ROOT" "$GROUP_NEXT_ROOT" "$ADAPT_NEXT_ROOT"
cd "$ROOT_DIR"

extend_arm_to_4k() {
  local arm="$1"
  local config_name="$2"
  local src_adapt="$BASE_2K_ADAPT/$arm"
  local arm_adapt="$ADAPT_4K_ROOT/$arm"
  local arm_eval="$GROUP_4K_ROOT/$arm"
  local resume_state="$src_adapt/training_state_step_2000.pt"
  mkdir -p "$arm_adapt" "$arm_eval"

  if [[ ! -f "$resume_state" ]]; then
    echo "[continue] missing resume state: $resume_state" >&2
    exit 1
  fi

  local metrics="$arm_eval/step_4000/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[continue] 4k $arm already complete"
    return 0
  fi

  if [[ -s "$arm_adapt/finetune_report.json" && -e "$arm_adapt/step_4000" ]]; then
    echo "[continue] reusing 4k adaptation=$arm_adapt/step_4000"
  else
    # Keep output-dir = source adapt dir when possible so resume paths stay
    # co-located; otherwise copy pointer via --resume-from into a new dir.
    if [[ "$arm_adapt" != "$src_adapt" ]]; then
      # Fresh output dir: load weights/optimizer from explicit resume-from while
      # still naming the original untrained source for identity checks.
      if [[ -e "$arm_adapt/finetune_report.json" || -e "$arm_adapt/step_4000" ]]; then
        echo "[continue] invalid existing 4k adaptation: $arm_adapt" >&2
        exit 1
      fi
      echo "[continue] extend $arm 2k->4k config=$config_name"
      env -u DISABLE_COMPILE \
        PYTHONPATH="$ROOT_DIR" \
        TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/ttt" \
        "$PYTHON_BIN" finetune_checkpoint.py \
          --config-name "$config_name" \
          --checkpoint "$SOURCE_CHECKPOINT" \
          --resume-from "$resume_state" \
          --data-path "$EASY_DATA" \
          --output-dir "$arm_adapt" \
          --adapt-epochs 4200 \
          --max-steps 4000 \
          --log-every "$LOG_EVERY" \
          "global_batch_size=$TTT_BATCH_SIZE"
    else
      echo "[continue] extend in-place $arm 2k->4k"
      env -u DISABLE_COMPILE \
        PYTHONPATH="$ROOT_DIR" \
        TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/ttt" \
        "$PYTHON_BIN" finetune_checkpoint.py \
          --config-name "$config_name" \
          --checkpoint "$SOURCE_CHECKPOINT" \
          --resume \
          --data-path "$EASY_DATA" \
          --output-dir "$arm_adapt" \
          --adapt-epochs 4200 \
          --max-steps 4000 \
          --log-every "$LOG_EVERY" \
          "global_batch_size=$TTT_BATCH_SIZE"
    fi
  fi

  echo "[continue] AIRV-32 4k arm=$arm"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$config_name" \
      --checkpoint "$arm_adapt/step_4000" \
      --output-dir "$arm_eval" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$EASY_DATA]" \
      "data_paths_test=[$EASY_DATA]"
}

run_next_arm() {
  local arm="$1"
  local config_name="$2"
  local arm_adapt="$ADAPT_NEXT_ROOT/$arm"
  local arm_eval="$GROUP_NEXT_ROOT/$arm"
  mkdir -p "$arm_adapt" "$arm_eval"

  local metrics="$arm_eval/step_2000/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[continue] next24 $arm already complete"
    return 0
  fi

  if [[ -s "$arm_adapt/finetune_report.json" && -e "$arm_adapt/step_2000" ]]; then
    echo "[continue] reusing next24 adaptation=$arm_adapt/step_2000"
  else
    if [[ -e "$arm_adapt/finetune_report.json" || -e "$arm_adapt/step_2000" ]]; then
      echo "[continue] invalid existing next24 adaptation: $arm_adapt" >&2
      exit 1
    fi
    echo "[continue] next24 TTT arm=$arm steps=2000 config=$config_name"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$NEXT_DATA" \
        --output-dir "$arm_adapt" \
        --adapt-epochs 2100 \
        --max-steps 2000 \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
  fi

  echo "[continue] AIRV-32 next24 arm=$arm"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$config_name" \
      --checkpoint "$arm_adapt/step_2000" \
      --output-dir "$arm_eval" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$NEXT_DATA]" \
      "data_paths_test=[$NEXT_DATA]"
}

write_summary() {
  local group_root="$1"
  local adapt_root="$2"
  local steps="$3"
  local metric_prefix="$4"
  local experiment_name="$5"
  "$PYTHON_BIN" - "$group_root" "$adapt_root" "$steps" "$metric_prefix" "$experiment_name" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root, adapt_root, steps, metric_prefix, experiment = sys.argv[1:]
group_root = Path(group_root)
adapt_root = Path(adapt_root)
steps = int(steps)

def load_arm(arm: str) -> dict:
    evaluation = json.loads(
        (group_root / arm / f"step_{steps}" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    report = json.loads(
        (adapt_root / arm / "finetune_report.json").read_text(encoding="utf-8")
    )
    metrics = evaluation["metrics"]
    return {
        "branch": arm,
        "ttt_steps": steps,
        "ttt_seconds": report["runtime_seconds"][
            "training_loop_including_interval_saves"
        ],
        **{
            f"pass_at_{k}": metrics[f"ARC/{metric_prefix}/pass@{k}"]
            for k in (1, 2, 5, 10, 32)
        },
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(group_root / arm / f"step_{steps}" / "metrics.json"),
        "checkpoint": str(adapt_root / arm / f"step_{steps}"),
    }

control = load_arm("control")
treatment = load_arm("input_denoising_lite")
summary = {
    "format_version": 1,
    "experiment": experiment,
    "protocol": {
        "input_corruption": "50% clean, 25% mask@10%, 25% mask@25%",
        "lambda_x": 0.03,
        "feedback": False,
        "support_corruption": False,
        "eval_inputs": "clean_clamped",
    },
    "control": control,
    "treatment": treatment,
    "delta": {
        **{
            f"pass_at_{k}": treatment[f"pass_at_{k}"] - control[f"pass_at_{k}"]
            for k in (1, 2, 5, 10, 32)
        },
        "cell_accuracy": treatment["cell_accuracy"] - control["cell_accuracy"],
        "lm_loss": treatment["lm_loss"] - control["lm_loss"],
        "ttt_seconds": treatment["ttt_seconds"] - control["ttt_seconds"],
    },
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
}

echo "[continue] phase=easy24_4k"
extend_arm_to_4k control "$CONTROL_CONFIG"
extend_arm_to_4k input_denoising_lite "$TREATMENT_CONFIG"
write_summary "$GROUP_4K_ROOT" "$ADAPT_4K_ROOT" 4000 arc1_easy \
  cj_drm_lite_reconstruction_only_vs_matched_control_ttt4k_easy24

echo "[continue] phase=next24_2k_confirmation"
run_next_arm control "$NEXT_CONTROL_CONFIG"
run_next_arm input_denoising_lite "$NEXT_TREATMENT_CONFIG"
write_summary "$GROUP_NEXT_ROOT" "$ADAPT_NEXT_ROOT" 2000 arc1_easy_next \
  cj_drm_lite_reconstruction_only_vs_matched_control_ttt2k_easy_next24

echo "[continue] complete"
echo "  4k summary=$GROUP_4K_ROOT/summary.json"
echo "  next24 summary=$GROUP_NEXT_ROOT/summary.json"
