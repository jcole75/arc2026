#!/usr/bin/env bash
set -euo pipefail

# Extend all CJ-DRM-lite ladder arms on arc1_easy24 to 12k optimizer steps
# (resume from latest training states), then AIRV-32 eval and write summary.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control/step_0}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_input_denoising_ttt12k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TARGET_STEPS="${DRM_TTT_MAX_STEPS:-12000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-13000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-200}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy}"

# Latest resumable training states from the ladder program.
RESUME_CONTROL="${DRM_RESUME_CONTROL:-$ROOT_DIR/checkpoints/local_arc1_easy_input_denoising_lite_ttt4k_airv32_seed42/control/training_state_step_4000.pt}"
RESUME_LITE="${DRM_RESUME_LITE:-$ROOT_DIR/checkpoints/local_arc1_easy_input_denoising_lite_ttt4k_airv32_seed42/input_denoising_lite/training_state_step_4000.pt}"
RESUME_CONTEXT="${DRM_RESUME_CONTEXT:-$ROOT_DIR/checkpoints/local_arc1_easy_input_denoising_context_ttt4k_airv32_seed42/input_denoising_lite_context/training_state_step_4000.pt}"
RESUME_FEEDBACK="${DRM_RESUME_FEEDBACK:-$ROOT_DIR/checkpoints/local_arc1_easy_input_denoising_feedback_ttt2k_airv32_seed42/input_denoising_lite_feedback/training_state_step_2000.pt}"

CONFIG_CONTROL="${DRM_CONFIG_CONTROL:-cfg_local_arc1_easy_support_eval}"
CONFIG_LITE="${DRM_CONFIG_LITE:-cfg_local_arc1_easy_support_eval_input_denoising_lite}"
CONFIG_CONTEXT="${DRM_CONFIG_CONTEXT:-cfg_local_arc1_easy_support_eval_input_denoising_lite_context}"
CONFIG_FEEDBACK="${DRM_CONFIG_FEEDBACK:-cfg_local_arc1_easy_support_eval_input_denoising_lite_feedback}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

run_arm() {
  local arm="$1"
  local config_name="$2"
  local resume_state="$3"
  local arm_adapt="$ADAPT_ROOT/$arm"
  local arm_eval="$GROUP_ROOT/$arm"
  mkdir -p "$arm_adapt" "$arm_eval"

  if [[ ! -f "$resume_state" ]]; then
    echo "[12k] missing resume state for $arm: $resume_state" >&2
    exit 1
  fi

  local metrics="$arm_eval/step_${TARGET_STEPS}/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[12k] $arm already complete"
    return 0
  fi

  if [[ -s "$arm_adapt/finetune_report.json" && -e "$arm_adapt/step_${TARGET_STEPS}" ]]; then
    echo "[12k] reusing adaptation=$arm_adapt/step_${TARGET_STEPS}"
  else
    if [[ -e "$arm_adapt/finetune_report.json" || -e "$arm_adapt/step_${TARGET_STEPS}" ]]; then
      echo "[12k] invalid existing adaptation: $arm_adapt" >&2
      exit 1
    fi
    echo "[12k] resume $arm -> ${TARGET_STEPS} config=$config_name from=$resume_state"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --resume-from "$resume_state" \
        --data-path "$DATA_PATH" \
        --output-dir "$arm_adapt" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TARGET_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
  fi

  echo "[12k] AIRV-32 arm=$arm"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$config_name" \
      --checkpoint "$arm_adapt/step_${TARGET_STEPS}" \
      --output-dir "$arm_eval" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
}

run_arm control "$CONFIG_CONTROL" "$RESUME_CONTROL"
run_arm input_denoising_lite "$CONFIG_LITE" "$RESUME_LITE"
run_arm input_denoising_lite_context "$CONFIG_CONTEXT" "$RESUME_CONTEXT"
run_arm input_denoising_lite_feedback "$CONFIG_FEEDBACK" "$RESUME_FEEDBACK"

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$TARGET_STEPS" "$METRIC_PREFIX" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root, adapt_root, steps, metric_prefix = sys.argv[1:]
group_root = Path(group_root)
adapt_root = Path(adapt_root)
steps = int(steps)
arms = (
    "control",
    "input_denoising_lite",
    "input_denoising_lite_context",
    "input_denoising_lite_feedback",
)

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
        "exact_accuracy": metrics["all"].get("exact_accuracy"),
        "metrics_path": str(group_root / arm / f"step_{steps}" / "metrics.json"),
        "checkpoint": str(adapt_root / arm / f"step_{steps}"),
    }

rows = {arm: load_arm(arm) for arm in arms}
control = rows["control"]

def delta(arm: str) -> dict:
    treatment = rows[arm]
    return {
        **{
            f"pass_at_{k}": treatment[f"pass_at_{k}"] - control[f"pass_at_{k}"]
            for k in (1, 2, 5, 10, 32)
        },
        "cell_accuracy": treatment["cell_accuracy"] - control["cell_accuracy"],
        "lm_loss": treatment["lm_loss"] - control["lm_loss"],
        "ttt_seconds": treatment["ttt_seconds"] - control["ttt_seconds"],
    }

summary = {
    "format_version": 1,
    "experiment": "cj_drm_lite_ladder_ttt12k_easy24",
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "target_steps": steps,
        "arms": {
            "control": "no input denoising",
            "input_denoising_lite": "recon-only λ_X=0.03",
            "input_denoising_lite_context": "lite + context λ_C=0.02",
            "input_denoising_lite_feedback": "context + zero-init feedback",
        },
        "eval_inputs": "clean_clamped",
        "eval_support": "clean",
        "airv": 32,
    },
    "rows": rows,
    "delta_vs_control": {
        arm: delta(arm) for arm in arms if arm != "control"
    },
    "delta_vs_lite": {
        arm: {
            **{
                f"pass_at_{k}": rows[arm][f"pass_at_{k}"]
                - rows["input_denoising_lite"][f"pass_at_{k}"]
                for k in (1, 2, 5, 10, 32)
            },
            "cell_accuracy": (
                rows[arm]["cell_accuracy"]
                - rows["input_denoising_lite"]["cell_accuracy"]
            ),
            "lm_loss": rows[arm]["lm_loss"] - rows["input_denoising_lite"]["lm_loss"],
        }
        for arm in (
            "input_denoising_lite_context",
            "input_denoising_lite_feedback",
        )
    },
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[12k] complete summary=$GROUP_ROOT/summary.json"
