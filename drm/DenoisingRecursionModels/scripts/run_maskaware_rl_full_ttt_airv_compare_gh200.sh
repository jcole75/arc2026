#!/usr/bin/env bash
set -euo pipefail

# Clean post-TTT mask-aware RL experiment:
#   source -> one shared TTT checkpoint
#     control:   shared TTT -> AIRV-1000
#     treatment: shared TTT -> support-only RL -> AIRV-1000

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SOURCE_RUN_ID="${DRM_SOURCE_RUN_ID:-support_aux_20k_ablation_20260717_vicreg}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$REMOTE_BASE/checkpoints/$SOURCE_RUN_ID/all_config.yaml}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/$SOURCE_RUN_ID/step_20000}"
GROUP_ID="${DRM_GROUP_ID:-maskaware_rl_postttt2k_airv1000_20260720}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_vicreg_eval}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
RL_STEPS="${DRM_RL_STEPS:-1000}"
RL_PROMPT_BATCH_SIZE="${DRM_RL_PROMPT_BATCH_SIZE:-4}"
RL_GROUP_SIZE="${DRM_RL_GROUP_SIZE:-6}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
TTT_DIR="${DRM_TTT_DIR:-$REMOTE_BASE/checkpoints/full_ttt_airv/$GROUP_ID/shared_ttt}"
RL_DIR="${DRM_RL_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/rl}"
TTT_CHECKPOINT="$TTT_DIR/step_$TTT_STEPS"
RL_CHECKPOINT="$RL_DIR/step_$RL_STEPS"

mkdir -p "$GROUP_ROOT" "$TTT_DIR" "$RL_DIR"
cd "$ROOT_DIR"

validate_adaptation() {
  local report="$TTT_DIR/finetune_report.json"
  [[ -s "$report" && -s "$TTT_CHECKPOINT" ]] || return 1
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$TTT_CHECKPOINT" "$TTT_STEPS" <<'PY'
import json
from pathlib import Path
import sys

report_path, source_checkpoint, adapted_checkpoint, expected_steps = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert report["adaptation"]["checkpoint"] == adapted_checkpoint
assert int(report["adaptation"]["optimizer_steps"]) == int(expected_steps)
assert report["adaptation"]["config"]["support_aux_loss"] == "vicreg"
PY
}

validate_rl() {
  [[ -s "$RL_CHECKPOINT" && -s "$RL_DIR/rl_run.json" ]] || return 1
  "$PYTHON_BIN" - "$RL_DIR/rl_run.json" "$TTT_CHECKPOINT" "$DATA_PATH" <<'PY'
import json
from pathlib import Path
import sys

metadata_path, ttt_checkpoint, data_path = sys.argv[1:]
metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
assert metadata["load_checkpoint"] == ttt_checkpoint
assert metadata["data_path"] == data_path
PY
}

validate_metrics() {
  local metrics_path="$1" checkpoint="$2" step="$3"
  [[ -s "$metrics_path" ]] || return 1
  "$PYTHON_BIN" - "$metrics_path" "$checkpoint" "$step" <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, checkpoint, expected_step = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == checkpoint
assert int(payload["step"]) == int(expected_step)
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

evaluate_branch() {
  local label="$1" checkpoint="$2" step="$3"
  local eval_dir="$GROUP_ROOT/$label"
  local metrics="$eval_dir/step_$step/metrics.json"

  if validate_metrics "$metrics" "$checkpoint" "$step"; then
    echo "[postttt] branch=$label already complete metrics=$metrics"
    return
  fi

  mkdir -p "$eval_dir"
  echo "[postttt] branch=$label starting full 130-task AIRV-1000"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
    "$PYTHON_BIN" -u evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$checkpoint" \
      --output-dir "$eval_dir" \
      --step "$step" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics" "$checkpoint" "$step"
}

{
  echo "group_id=$GROUP_ID"
  echo "host=$(hostname)"
  echo "started_at=$(date -Is)"
  echo "protocol=shared_ttt_then_control_vs_support_only_rl_then_airv"
  echo "config=$CONFIG_NAME"
  echo "dataset=$DATA_PATH"
  echo "rl_split=train"
  echo "query_split=test"
  echo "parent_tasks=130"
  echo "airv_views_per_parent=1000"
  echo "ttt_steps=$TTT_STEPS"
  echo "ttt_batch_size=$TTT_BATCH_SIZE"
  echo "rl_steps=$RL_STEPS"
  echo "rl_prompt_batch_size=$RL_PROMPT_BATCH_SIZE"
  echo "rl_group_size=$RL_GROUP_SIZE"
  echo "eval_batch_size=$EVAL_BATCH_SIZE"
  echo "source_checkpoint=$SOURCE_CHECKPOINT"
} | tee "$GROUP_ROOT/manifest.txt"

if validate_adaptation; then
  echo "[postttt] reusing shared TTT checkpoint=$TTT_CHECKPOINT"
else
  if [[ -e "$TTT_DIR/finetune_report.json" || -e "$TTT_CHECKPOINT" ]]; then
    echo "[postttt] incomplete or invalid shared TTT artifacts in $TTT_DIR" >&2
    exit 1
  fi
  echo "[postttt] starting one shared TTT-$TTT_STEPS stage"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" -u finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$TTT_DIR" \
      --adapt-epochs "$TTT_EPOCHS" \
      --max-steps "$TTT_STEPS" \
      --log-every 100 \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation
fi

# The control is the exact shared TTT checkpoint with no additional updates.
evaluate_branch control_ttt_only "$TTT_CHECKPOINT" "$TTT_STEPS"

# The treatment starts from the identical TTT artifact and consumes only the
# support-derived training split. Query labels live in the test split and are
# not visible to train_drm_rl.py.
if validate_rl; then
  echo "[postttt] reusing support-only RL checkpoint=$RL_CHECKPOINT"
else
  if [[ -e "$RL_DIR/rl_run.json" || -e "$RL_CHECKPOINT" ]]; then
    echo "[postttt] incomplete or invalid RL artifacts in $RL_DIR" >&2
    exit 1
  fi
  echo "[postttt] starting support-only mask-aware RL-$RL_STEPS"
  "$PYTHON_BIN" -u train_drm_rl.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$TTT_CHECKPOINT" \
    --data-path "$DATA_PATH" \
    --output-dir "$RL_DIR" \
    --run-name "${GROUP_ID}_support_rl" \
    --steps "$RL_STEPS" \
    --prompt-batch-size "$RL_PROMPT_BATCH_SIZE" \
    --group-size "$RL_GROUP_SIZE" \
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

evaluate_branch treatment_ttt_then_rl "$RL_CHECKPOINT" "$RL_STEPS"

"$PYTHON_BIN" - "$GROUP_ROOT" "$TTT_STEPS" "$RL_STEPS" <<'PY'
import json
from pathlib import Path
import sys

root, ttt_step, rl_step = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
paths = {
    "control_ttt_only": root / "control_ttt_only" / f"step_{ttt_step}" / "metrics.json",
    "treatment_ttt_then_rl": root / "treatment_ttt_then_rl" / f"step_{rl_step}" / "metrics.json",
}
summary = {}
for label, path in paths.items():
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    summary[label] = {
        "checkpoint": payload["checkpoint"],
        "ARC/pass@1": metrics["ARC/pass@1"],
        "ARC/pass@2": metrics["ARC/pass@2"],
        "ARC/pass@5": metrics["ARC/pass@5"],
        "ARC/pass@10": metrics["ARC/pass@10"],
        "ARC/pass@100": metrics["ARC/pass@100"],
        "ARC/pass@1000": metrics["ARC/pass@1000"],
        "ARC/arc2_holdout30/pass@1": metrics["ARC/arc2_holdout30/pass@1"],
        "ARC/arc15_hard100/pass@1": metrics["ARC/arc15_hard100/pass@1"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "benchmark": payload["benchmark"],
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[postttt] complete summary=$GROUP_ROOT/summary.json"
