#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-arc_drm_support_diverse_queue}"

SOURCE_RUN_ID="${DRM_SOURCE_RUN_ID:-drm_w1024_support_idfree_diverse2p4m_80_15_5_100k_20260716}"
SOURCE_CHECKPOINT="$REMOTE_BASE/checkpoints/$SOURCE_RUN_ID/step_100000"
SOURCE_METRICS="${DRM_SOURCE_METRICS:-$REMOTE_BASE/runs/$SOURCE_RUN_ID/evals/full_ttt_airv/step100000_support_idfree_diverse2p4m_ttt2k_airv_aug1000_20260717/step_2000/metrics.json}"
BASELINE_METRICS="${DRM_BASELINE_METRICS:-$REMOTE_BASE/runs/drm_w1024_support_idfree_nvarcv2_80_arcmega15_arcgen2_5_20260715/evals/full_ttt_airv/step100000_support_idfree_ttt2k_airv_aug1000_20260716/step_2000/metrics.json}"

DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug100}"
GROUP_ID="${DRM_GROUP_ID:-support_aux_20k_ablation_20260717}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"

mkdir -p "$GROUP_ROOT"
echo "[aux-queue] waiting for prior session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do
  sleep 60
done

for required in "$SOURCE_CHECKPOINT" "$SOURCE_METRICS" "$BASELINE_METRICS"; do
  if [[ ! -s "$required" ]]; then
    echo "[aux-queue] required artifact is missing: $required" >&2
    exit 1
  fi
done
if [[ ! -d "$EVAL_DATA_PATH" ]]; then
  echo "[aux-queue] AIRV-100 dataset is missing: $EVAL_DATA_PATH" >&2
  exit 1
fi

echo "[aux-queue] checking exact-pass improvement gate"
if ! "$PYTHON_BIN" - "$SOURCE_METRICS" "$BASELINE_METRICS" "$GROUP_ROOT/gate.json" <<'PY'
import json
import os
from pathlib import Path
import sys

source_path, baseline_path, output_path = map(Path, sys.argv[1:])
source = json.loads(source_path.read_text(encoding="utf-8"))["metrics"]
baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["metrics"]
keys = sorted(
    key
    for key in set(source).intersection(baseline)
    if isinstance(key, str) and key.startswith("ARC/") and "pass@" in key
)
improvements = {
    key: {"baseline": float(baseline[key]), "source": float(source[key])}
    for key in keys
    if float(source[key]) > float(baseline[key])
}
payload = {
    "source_metrics": str(source_path),
    "baseline_metrics": str(baseline_path),
    "improvements": improvements,
    "passed": bool(improvements),
}
temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output_path)
print(json.dumps(payload, indent=2, sort_keys=True))
raise SystemExit(0 if improvements else 2)
PY
then
  echo "[aux-queue] current run did not beat the 50k-family support baseline; stopping"
  exit 0
fi

run_branch() {
  local branch="$1"
  local config_name="$2"
  local run_id="${GROUP_ID}_${branch}"
  local run_root="$REMOTE_BASE/runs/$run_id"
  local checkpoint_dir="$REMOTE_BASE/checkpoints/$run_id"

  echo "[aux-queue] training branch=$branch config=$config_name"
  ROOT_DIR="$ROOT_DIR" \
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_REMOTE_BASE="$REMOTE_BASE" \
  DRM_DATASET_DIR="$DATASET_DIR" \
  DRM_TOTAL_FAMILIES=2400000 \
  DRM_SEED=42 \
  DRM_RUN_ID="$run_id" \
  DRM_RUN_ROOT="$run_root" \
  DRM_CHECKPOINT_DIR="$checkpoint_dir" \
  DRM_GLOBAL_BATCH_SIZE=128 \
  DRM_MAX_STEPS=20000 \
  DRM_EPOCHS=1 \
  DRM_CHECKPOINT_INTERVAL=5000 \
  DRM_CONFIG_NAME="$config_name" \
  DRM_LOAD_CHECKPOINT="$SOURCE_CHECKPOINT" \
  WANDB_RUN_ID="$run_id" \
  WANDB_RESUME=allow \
  bash "$ROOT_DIR/scripts/run_pretrain_80_15_5.sh"

  if [[ ! -s "$checkpoint_dir/step_20000" ]]; then
    echo "[aux-queue] branch ended without step_20000: $branch" >&2
    exit 1
  fi
}

evaluate_branch() {
  local branch="$1"
  local run_id="${GROUP_ID}_${branch}"
  local source_checkpoint="$REMOTE_BASE/checkpoints/$run_id/step_20000"
  local eval_name="${branch}_step20000_ttt2k_airv_aug100_20260718"
  local adapt_dir="$REMOTE_BASE/checkpoints/support_aux_screens/$GROUP_ID/$eval_name"
  local eval_dir="$REMOTE_BASE/runs/$run_id/evals/support_aux_screen/$eval_name"

  echo "[aux-queue] AIRV-100 screen branch=$branch"
  DRM_PYTHON="$PYTHON_BIN" \
  DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_eval \
  DRM_TTT_BATCH_SIZE=160 DRM_TTT_ADAPT_EPOCHS=2000 DRM_TTT_MAX_STEPS=2000 \
  DRM_TTT_COMPILE=1 DRM_EVAL_BATCH_SIZE=512 \
  DRM_ADAPT_DIR="$adapt_dir" DRM_EVAL_DIR="$eval_dir" \
  bash "$ROOT_DIR/scripts/run_local_bounded_full_eval.sh" \
    "$source_checkpoint" "$EVAL_DATA_PATH" "$eval_name"

  local metrics="$eval_dir/step_2000/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    echo "[aux-queue] screen ended without metrics: $branch" >&2
    exit 1
  fi
  printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
}

run_branch control cfg_pretrain_support_idfree_control20k
run_branch vicreg cfg_pretrain_support_idfree_vicreg20k
run_branch infonce cfg_pretrain_support_idfree_infonce20k

evaluate_branch control
evaluate_branch vicreg
evaluate_branch infonce

CONTROL_METRICS="$(<"$GROUP_ROOT/control_metrics_path.txt")"
VICREG_METRICS="$(<"$GROUP_ROOT/vicreg_metrics_path.txt")"
INFONCE_METRICS="$(<"$GROUP_ROOT/infonce_metrics_path.txt")"
"$PYTHON_BIN" "$ROOT_DIR/scripts/summarize_support_aux_ablation.py" \
  --metrics "control=$CONTROL_METRICS" \
  --metrics "vicreg=$VICREG_METRICS" \
  --metrics "infonce=$INFONCE_METRICS" \
  --output "$GROUP_ROOT/summary.json"

echo "[aux-queue] complete summary=$GROUP_ROOT/summary.json"
echo "[aux-queue] full AIRV-1000 intentionally not started"
