#!/usr/bin/env bash
set -euo pipefail

# Head-to-head: matched control vs CJ-DRM-lite reconstruction-only
# (independent mild X masking + masked-token X reconstruction, clean X at eval).

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control/step_0}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_input_denoising_lite_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2100}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy}"
CONTROL_CONFIG="${DRM_CONTROL_CONFIG:-cfg_local_arc1_easy_support_eval}"
TREATMENT_CONFIG="${DRM_TREATMENT_CONFIG:-cfg_local_arc1_easy_support_eval_input_denoising_lite}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

validate_source() {
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
assert path.is_file(), path
payload = torch.load(path, map_location="cpu", weights_only=False)
assert int(payload.get("step", -1)) == 0 or payload.get("stage") in {
    "untrained_support_variant_initialization",
    "untrained_ablation_initialization",
}
assert Path(path).is_file()
PY
}

run_arm() {
  local arm="$1"
  local config_name="$2"
  local arm_adapt="$ADAPT_ROOT/$arm"
  local arm_eval="$GROUP_ROOT/$arm"
  mkdir -p "$arm_adapt" "$arm_eval"

  local metrics="$arm_eval/step_${TTT_STEPS}/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[input-denoise] $arm already complete"
    return 0
  fi

  if [[ -s "$arm_adapt/finetune_report.json" && -e "$arm_adapt/step_${TTT_STEPS}" ]]; then
    echo "[input-denoise] reusing adaptation=$arm_adapt/step_${TTT_STEPS}"
  else
    if [[ -e "$arm_adapt/finetune_report.json" || -e "$arm_adapt/step_${TTT_STEPS}" ]]; then
      echo "[input-denoise] invalid existing adaptation: $arm_adapt" >&2
      exit 1
    fi
    echo "[input-denoise] TTT arm=$arm steps=$TTT_STEPS batch=$TTT_BATCH_SIZE config=$config_name"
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

  echo "[input-denoise] AIRV-32 arm=$arm batch=$EVAL_BATCH_SIZE"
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

validate_source
run_arm control "$CONTROL_CONFIG"
run_arm input_denoising_lite "$TREATMENT_CONFIG"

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
        "metrics_path": str(group_root / arm / f"step_{steps}" / "metrics.json"),
        "checkpoint": str(adapt_root / arm / f"step_{steps}"),
    }

control = load_arm("control")
treatment = load_arm("input_denoising_lite")
summary = {
    "format_version": 1,
    "experiment": "cj_drm_lite_reconstruction_only_vs_matched_control",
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
        "ttt_seconds": treatment["ttt_seconds"] - control["ttt_seconds"],
    },
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[input-denoise] complete summary=$GROUP_ROOT/summary.json"
