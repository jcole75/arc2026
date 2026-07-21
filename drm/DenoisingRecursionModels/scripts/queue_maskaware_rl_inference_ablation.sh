#!/usr/bin/env bash
set -euo pipefail

# Wait for the post-TTT RL experiment to materialize both checkpoints, then
# compare random and confidence remasking with an explicitly matched eval seed.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
UPSTREAM_SESSION="${DRM_UPSTREAM_SESSION:-drm_rl_postttt_airv1k}"
UPSTREAM_GROUP="${DRM_UPSTREAM_GROUP:-maskaware_rl_postttt2k_airv1000_20260720}"
GROUP_ID="${DRM_GROUP_ID:-maskaware_rl_postttt_inference_ablation_airv1000_20260720}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_vicreg_eval}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"
EVAL_SEED="${DRM_EVAL_SEED:-424242}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
RL_STEPS="${DRM_RL_STEPS:-1000}"
TTT_CHECKPOINT="${DRM_TTT_CHECKPOINT:-$REMOTE_BASE/checkpoints/full_ttt_airv/$UPSTREAM_GROUP/shared_ttt/step_$TTT_STEPS}"
RL_CHECKPOINT="${DRM_RL_CHECKPOINT:-$REMOTE_BASE/checkpoints/$UPSTREAM_GROUP/rl/step_$RL_STEPS}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"

mkdir -p "$GROUP_ROOT"
cd "$ROOT_DIR"

while tmux has-session -t "$UPSTREAM_SESSION" 2>/dev/null; do
  echo "[inference-ablation] waiting for upstream session=$UPSTREAM_SESSION"
  sleep 60
done

[[ -s "$TTT_CHECKPOINT" ]] || {
  echo "[inference-ablation] missing TTT checkpoint: $TTT_CHECKPOINT" >&2
  exit 1
}
[[ -s "$RL_CHECKPOINT" ]] || {
  echo "[inference-ablation] missing RL checkpoint: $RL_CHECKPOINT" >&2
  exit 1
}

validate_metrics() {
  local path="$1" checkpoint="$2" step="$3"
  [[ -s "$path" ]] || return 1
  "$PYTHON_BIN" - "$path" "$checkpoint" "$step" <<'PY'
import json
import math
from pathlib import Path
import sys

path, checkpoint, step = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == checkpoint
assert int(payload["step"]) == int(step)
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
  local confidence="false"
  [[ "$remasking" == "confidence" ]] && confidence="true"
  local output_dir="$GROUP_ROOT/${remasking}_${label}"
  local metrics="$output_dir/step_$step/metrics.json"

  if validate_metrics "$metrics" "$checkpoint" "$step"; then
    echo "[inference-ablation] already complete remasking=$remasking branch=$label"
    return
  fi

  mkdir -p "$output_dir"
  echo "[inference-ablation] starting remasking=$remasking branch=$label seed=$EVAL_SEED"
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
  echo "dataset=$DATA_PATH"
  echo "parent_tasks=130"
  echo "airv_views_per_parent=1000"
  echo "eval_seed=$EVAL_SEED"
  echo "eval_batch_size=$EVAL_BATCH_SIZE"
  echo "control_checkpoint=$TTT_CHECKPOINT"
  echo "rl_checkpoint=$RL_CHECKPOINT"
} | tee "$GROUP_ROOT/manifest.txt"

for remasking in confidence random; do
  evaluate_one "$remasking" control "$TTT_CHECKPOINT" "$TTT_STEPS"
  evaluate_one "$remasking" rl "$RL_CHECKPOINT" "$RL_STEPS"
done

"$PYTHON_BIN" - "$GROUP_ROOT" "$TTT_STEPS" "$RL_STEPS" <<'PY'
import json
from pathlib import Path
import sys

root, ttt_step, rl_step = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
summary = {}
for remasking in ("random", "confidence"):
    for label, step in (("control", ttt_step), ("rl", rl_step)):
        path = root / f"{remasking}_{label}" / f"step_{step}" / "metrics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        summary[f"{remasking}_{label}"] = {
            "checkpoint": payload["checkpoint"],
            "ARC/pass@1": metrics["ARC/pass@1"],
            "ARC/pass@2": metrics["ARC/pass@2"],
            "ARC/pass@5": metrics["ARC/pass@5"],
            "ARC/pass@10": metrics["ARC/pass@10"],
            "ARC/pass@100": metrics["ARC/pass@100"],
            "ARC/pass@1000": metrics["ARC/pass@1000"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "benchmark": payload["benchmark"],
        }
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[inference-ablation] complete summary=$GROUP_ROOT/summary.json"
