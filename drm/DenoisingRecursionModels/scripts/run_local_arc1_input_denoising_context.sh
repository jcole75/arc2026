#!/usr/bin/env bash
set -euo pipefail

# Matched head-to-head: CJ-DRM-lite reconstruction-only vs + support-context
# consistency (weight 0.02).  Uses arc1_easy24 for untrained/small screens.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control/step_0}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_input_denoising_context_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
# Prefer reusing the completed reconstruction-only 2k arm when present.
LITE_REUSE_ROOT="${DRM_LITE_REUSE_ROOT:-$ROOT_DIR/results/local_arc1_easy_input_denoising_lite_ttt2k_airv32_seed42}"
LITE_REUSE_ADAPT="${DRM_LITE_REUSE_ADAPT:-$ROOT_DIR/checkpoints/local_arc1_easy_input_denoising_lite_ttt2k_airv32_seed42}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2100}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
LITE_CONFIG="${DRM_LITE_CONFIG:-cfg_local_arc1_easy_support_eval_input_denoising_lite}"
CONTEXT_CONFIG="${DRM_CONTEXT_CONFIG:-cfg_local_arc1_easy_support_eval_input_denoising_lite_context}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

run_or_reuse_arm() {
  local arm="$1"
  local config_name="$2"
  local reuse_eval="${3:-}"
  local reuse_adapt="${4:-}"
  local arm_adapt="$ADAPT_ROOT/$arm"
  local arm_eval="$GROUP_ROOT/$arm"
  mkdir -p "$arm_adapt" "$arm_eval"

  local metrics="$arm_eval/step_${TTT_STEPS}/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[context] $arm already complete"
    return 0
  fi

  # Reuse a prior matched reconstruction-only evaluation when requested.
  if [[ -n "$reuse_eval" && -s "$reuse_eval/input_denoising_lite/step_${TTT_STEPS}/metrics.json" ]]; then
    echo "[context] reusing prior lite metrics from $reuse_eval"
    mkdir -p "$arm_eval/step_${TTT_STEPS}"
    cp -a "$reuse_eval/input_denoising_lite/step_${TTT_STEPS}/metrics.json" \
      "$arm_eval/step_${TTT_STEPS}/metrics.json"
    if [[ -n "$reuse_adapt" && -s "$reuse_adapt/input_denoising_lite/finetune_report.json" ]]; then
      cp -a "$reuse_adapt/input_denoising_lite/finetune_report.json" \
        "$arm_adapt/finetune_report.json"
      # Point checkpoint path is only for bookkeeping in summary.
      if [[ -e "$reuse_adapt/input_denoising_lite/step_${TTT_STEPS}" ]]; then
        ln -sfn "$reuse_adapt/input_denoising_lite/step_${TTT_STEPS}" \
          "$arm_adapt/step_${TTT_STEPS}"
      fi
    fi
    return 0
  fi

  if [[ -s "$arm_adapt/finetune_report.json" && -e "$arm_adapt/step_${TTT_STEPS}" ]]; then
    echo "[context] reusing adaptation=$arm_adapt/step_${TTT_STEPS}"
  else
    if [[ -e "$arm_adapt/finetune_report.json" || -e "$arm_adapt/step_${TTT_STEPS}" ]]; then
      echo "[context] invalid existing adaptation: $arm_adapt" >&2
      exit 1
    fi
    echo "[context] TTT arm=$arm steps=$TTT_STEPS config=$config_name"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$DATA_PATH" \
        --output-dir "$arm_adapt" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
  fi

  echo "[context] AIRV-32 arm=$arm"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$arm_eval/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$config_name" \
      --checkpoint "$arm_adapt/step_${TTT_STEPS}" \
      --output-dir "$arm_eval" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
}

# Reconstruction-only baseline (reuse prior 2k if available).
run_or_reuse_arm input_denoising_lite "$LITE_CONFIG" "$LITE_REUSE_ROOT" "$LITE_REUSE_ADAPT"
# Context-consistency treatment.
run_or_reuse_arm input_denoising_lite_context "$CONTEXT_CONFIG"

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$TTT_STEPS" "$METRIC_PREFIX" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root, adapt_root, steps, metric_prefix = sys.argv[1:]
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

baseline = load_arm("input_denoising_lite")
treatment = load_arm("input_denoising_lite_context")
summary = {
    "format_version": 1,
    "experiment": "cj_drm_lite_plus_support_context_consistency_vs_reconstruction_only",
    "protocol": {
        "query_corruption": "50% clean, 25% mask@10%, 25% mask@25%",
        "lambda_x": 0.03,
        "feedback": False,
        "support_corruption": "mild cell mask on demos; >=1 clean pair",
        "lambda_context": 0.02,
        "eval_inputs": "clean_clamped",
        "eval_support": "clean",
    },
    "baseline_reconstruction_only": baseline,
    "treatment_context_consistency": treatment,
    "delta": {
        **{
            f"pass_at_{k}": treatment[f"pass_at_{k}"] - baseline[f"pass_at_{k}"]
            for k in (1, 2, 5, 10, 32)
        },
        "cell_accuracy": treatment["cell_accuracy"] - baseline["cell_accuracy"],
        "lm_loss": treatment["lm_loss"] - baseline["lm_loss"],
        "ttt_seconds": treatment["ttt_seconds"] - baseline["ttt_seconds"],
    },
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[context] complete summary=$GROUP_ROOT/summary.json"
