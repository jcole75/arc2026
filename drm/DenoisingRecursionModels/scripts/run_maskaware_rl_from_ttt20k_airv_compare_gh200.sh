#!/usr/bin/env bash
set -euo pipefail

# Reuse the completed 20k-TTT VICReg checkpoint. Do not run another TTT stage.
# Fork it into:
#   control:   TTT-20k -> AIRV-1000
#   treatment: TTT-20k -> support-only RL -> AIRV-1000
# Evaluate both with matched confidence and random remasking seeds.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
TTT_RUN="${DRM_TTT_RUN:-support_aux_long_ttt/support_aux_longttt20k_airv1000_20260718/vicreg_source20k_ttt20k_aux_vicreg_airv_aug1000_20260718}"
TTT_CHECKPOINT="${DRM_TTT_CHECKPOINT:-$REMOTE_BASE/checkpoints/$TTT_RUN/step_20000}"
TTT_REPORT="${DRM_TTT_REPORT:-$REMOTE_BASE/checkpoints/$TTT_RUN/finetune_report.json}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$REMOTE_BASE/checkpoints/support_aux_20k_ablation_20260717_vicreg/all_config.yaml}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_vicreg_eval}"
GROUP_ID="${DRM_GROUP_ID:-maskaware_rl_from_ttt20k_airv1000_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
RL_DIR="${DRM_RL_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/rl}"
RL_STEPS="${DRM_RL_STEPS:-1000}"
RL_CHECKPOINT="$RL_DIR/step_$RL_STEPS"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"
EVAL_SEED="${DRM_EVAL_SEED:-424242}"

mkdir -p "$GROUP_ROOT" "$RL_DIR"
cd "$ROOT_DIR"

"$PYTHON_BIN" - "$TTT_REPORT" "$TTT_CHECKPOINT" "$DATA_PATH" <<'PY'
import json
from pathlib import Path
import sys

report_path, checkpoint, data_path = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert adaptation["checkpoint"] == checkpoint
assert int(adaptation["optimizer_steps"]) == 20000
assert config["support_aux_loss"] == "vicreg"
assert config["data_paths"] == [data_path]
assert config["data_paths_test"] == [data_path]
assert Path(checkpoint).is_file()
PY

validate_rl() {
  [[ -s "$RL_CHECKPOINT" && -s "$RL_DIR/rl_run.json" ]] || return 1
  "$PYTHON_BIN" - "$RL_DIR/rl_run.json" "$TTT_CHECKPOINT" "$DATA_PATH" <<'PY'
import json
from pathlib import Path
import sys

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert metadata["load_checkpoint"] == sys.argv[2]
assert metadata["data_path"] == sys.argv[3]
PY
}

validate_metrics() {
  local path="$1" checkpoint="$2" step="$3"
  [[ -s "$path" ]] || return 1
  "$PYTHON_BIN" - "$path" "$checkpoint" "$step" <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
assert int(payload["step"]) == int(sys.argv[3])
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

evaluate_one() {
  local remasking="$1" label="$2" checkpoint="$3" step="$4"
  local confidence=false
  [[ "$remasking" == confidence ]] && confidence=true
  local output_dir="$GROUP_ROOT/${remasking}_${label}"
  local metrics="$output_dir/step_$step/metrics.json"

  if validate_metrics "$metrics" "$checkpoint" "$step"; then
    echo "[ttt20k-rl] already complete remasking=$remasking branch=$label"
    return
  fi

  mkdir -p "$output_dir"
  echo "[ttt20k-rl] evaluating remasking=$remasking branch=$label seed=$EVAL_SEED"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
    "$PYTHON_BIN" -u evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$checkpoint" \
      --output-dir "$output_dir" \
      --step "$step" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "eval_seed=$EVAL_SEED" \
      "arch.diffusion_inference_confidence_masking=$confidence"
  validate_metrics "$metrics" "$checkpoint" "$step"
}

{
  echo "group_id=$GROUP_ID"
  echo "host=$(hostname)"
  echo "started_at=$(date -Is)"
  echo "protocol=reuse_existing_ttt20k_then_control_vs_support_only_rl"
  echo "ttt_checkpoint=$TTT_CHECKPOINT"
  echo "ttt_steps=20000"
  echo "additional_ttt_steps=0"
  echo "rl_split=train"
  echo "query_split=test"
  echo "rl_steps=$RL_STEPS"
  echo "eval_seed=$EVAL_SEED"
  echo "dataset=$DATA_PATH"
} | tee "$GROUP_ROOT/manifest.txt"

if validate_rl; then
  echo "[ttt20k-rl] reusing RL checkpoint=$RL_CHECKPOINT"
else
  if [[ -e "$RL_DIR/rl_run.json" || -e "$RL_CHECKPOINT" ]]; then
    echo "[ttt20k-rl] incomplete or invalid RL artifacts in $RL_DIR" >&2
    exit 1
  fi
  echo "[ttt20k-rl] starting support-only RL from existing TTT-20k checkpoint"
  "$PYTHON_BIN" -u train_drm_rl.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$TTT_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output-dir "$RL_DIR" \
    --run-name "${GROUP_ID}_support_rl" \
    --steps "$RL_STEPS" \
    --prompt-batch-size 4 \
    --group-size 6 \
    --learning-rate 1e-6 \
    --sft-coef 0.25 \
    --position-coef 1.0 \
    --entropy-coef 0.001 \
    --token-temperature 0.9 \
    --position-temperature 0.5 \
    --gradient-boundaries 4 \
    --checkpoint-interval 100 \
    --max-grad-norm 1.0 \
    --seed 42 \
    --wandb-project ARC-2026-DRM-RL \
    --disable-compile
  validate_rl
fi

# Confidence-first follows the mask-aware paper; random preserves the released
# DRM inference protocol. Both pairs use the exact same explicit eval seed.
for remasking in confidence random; do
  evaluate_one "$remasking" control "$TTT_CHECKPOINT" 20000
  evaluate_one "$remasking" rl "$RL_CHECKPOINT" "$RL_STEPS"
done

"$PYTHON_BIN" - "$GROUP_ROOT" "$RL_STEPS" <<'PY'
import json
from pathlib import Path
import sys

root, rl_step = Path(sys.argv[1]), sys.argv[2]
summary = {}
for remasking in ("confidence", "random"):
    for label, step in (("control", "20000"), ("rl", rl_step)):
        path = root / f"{remasking}_{label}" / f"step_{step}" / "metrics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        summary[f"{remasking}_{label}"] = {
            "checkpoint": payload["checkpoint"],
            "pass@1": metrics["ARC/pass@1"],
            "pass@2": metrics["ARC/pass@2"],
            "pass@5": metrics["ARC/pass@5"],
            "pass@10": metrics["ARC/pass@10"],
            "pass@100": metrics["ARC/pass@100"],
            "pass@1000": metrics["ARC/pass@1000"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "benchmark": payload["benchmark"],
        }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[ttt20k-rl] complete summary=$GROUP_ROOT/summary.json"
