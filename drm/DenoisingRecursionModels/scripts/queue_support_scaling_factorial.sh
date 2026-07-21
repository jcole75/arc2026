#!/usr/bin/env bash
set -euo pipefail

# Shared-NFS, multi-GH200 worker for the small width/recurrence factorial:
# 20k diverse pretraining -> 20k full-weight TTT -> complete AIRV-1000.
# Atomic claim directories prevent two hosts from running the same arm.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
GROUP_ID="${DRM_GROUP_ID:-drm_support_scaling_20kpre_20kttt_airv1000_20260719}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
ARM_ORDER="${DRM_ARM_ORDER:-w512_c4 w512_c6 w768_c4 w768_c6}"
MAX_ARMS="${DRM_MAX_ARMS_PER_WORKER:-4}"

PRETRAIN_STEPS="${DRM_PRETRAIN_STEPS:-20000}"
PRETRAIN_BATCH_SIZE="${DRM_PRETRAIN_BATCH_SIZE:-128}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-2048}"

CLAIM_ROOT="$GROUP_ROOT/claims"
mkdir -p "$GROUP_ROOT" "$CLAIM_ROOT"
exec > >(tee -a "$GROUP_ROOT/worker_$(hostname).log") 2>&1

echo "[scaling] worker starting host=$(hostname) arm_order=$ARM_ORDER max_arms=$MAX_ARMS"
echo "[scaling] pretrain=${PRETRAIN_STEPS}x${PRETRAIN_BATCH_SIZE} ttt=${TTT_STEPS}x${TTT_BATCH_SIZE} airv_batch=$EVAL_BATCH_SIZE"

arm_settings() {
  local arm="$1"
  case "$arm" in
    w512_c2) WIDTH=512; CYCLES=2 ;;
    w512_c4) WIDTH=512; CYCLES=4 ;;
    w512_c6) WIDTH=512; CYCLES=6 ;;
    w768_c2) WIDTH=768; CYCLES=2 ;;
    w768_c4) WIDTH=768; CYCLES=4 ;;
    w768_c6) WIDTH=768; CYCLES=6 ;;
    w1024_c2) WIDTH=1024; CYCLES=2 ;;
    w1024_c4) WIDTH=1024; CYCLES=4 ;;
    w1280_c4) WIDTH=1280; CYCLES=4 ;;
    w1536_c2) WIDTH=1536; CYCLES=2 ;;
    w1536_c4) WIDTH=1536; CYCLES=4 ;;
    *) echo "[scaling] unknown arm: $arm" >&2; return 1 ;;
  esac
  PRETRAIN_CONFIG="cfg_pretrain_support_idfree_${arm}"
  EVAL_CONFIG="cfg_full_ttt_airv_support_${arm}_eval"
  RUN_ID="${GROUP_ID}_${arm}_pretrain"
  RUN_ROOT="$GROUP_ROOT/$arm/pretrain"
  CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/pretrain/$arm"
  SOURCE_CHECKPOINT="$CHECKPOINT_DIR/step_${PRETRAIN_STEPS}"
  ADAPT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted/$arm"
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_${TTT_STEPS}"
  EVAL_DIR="$GROUP_ROOT/$arm/eval"
  METRICS="$EVAL_DIR/step_${TTT_STEPS}/metrics.json"
}

validate_pretraining() {
  local config_path="$CHECKPOINT_DIR/all_config.yaml"
  [[ -s "$SOURCE_CHECKPOINT" && -s "$config_path" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$config_path" "$WIDTH" "$CYCLES" \
    "$PRETRAIN_STEPS" "$PRETRAIN_BATCH_SIZE" 2>/dev/null <<'PY'
from pathlib import Path
import sys
import torch
import yaml

checkpoint_path, config_path, width, cycles, steps, batch = sys.argv[1:]
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
assert int(payload["step"]) == int(steps)
assert int(payload["total_steps"]) == int(steps)
assert int(config["max_steps"]) == int(steps)
assert int(config["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == int(width)
assert int(config["arch"]["L_cycles"]) == int(cycles)
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
assert bool(config["support_context"]) is True
assert config["support_aux_loss"] == "none"
assert float(config["support_aux_weight"]) == 0.0
state = payload["model_state_dict"]
assert any(".support_encoder." in key for key in state)
assert not any(".puzzle_emb." in key for key in state)
PY
}

validate_adaptation() {
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" && -s "$ADAPTED_CHECKPOINT" ]] || return 1
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$WIDTH" "$CYCLES" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source_checkpoint, width, cycles, steps, batch = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == int(width)
assert int(config["arch"]["L_cycles"]) == int(cycles)
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
assert bool(config["support_context"]) is True
assert config["support_aux_loss"] == "none"
assert float(config["support_aux_weight"]) == 0.0
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  [[ -s "$METRICS" ]] || return 1
  "$PYTHON_BIN" - "$METRICS" "$ADAPTED_CHECKPOINT" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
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

write_summary() {
  "$PYTHON_BIN" - "$GROUP_ROOT" "$PRETRAIN_STEPS" "$PRETRAIN_BATCH_SIZE" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
pretrain_steps = int(sys.argv[2])
pretrain_batch = int(sys.argv[3])
step = int(sys.argv[4])
ttt_batch = int(sys.argv[5])
inference_batch = int(sys.argv[6])
summary = {
    "group_id": root.name,
    "protocol": {
        "pretrain_steps": pretrain_steps,
        "pretrain_batch": pretrain_batch,
        "ttt_steps": step,
        "ttt_batch": ttt_batch,
        "airv_views": 1000,
        "inference_batch": inference_batch,
    },
    "arms": {},
}
for arm in (
    "w512_c2",
    "w512_c4",
    "w512_c6",
    "w768_c2",
    "w768_c4",
    "w768_c6",
    "w1024_c2",
    "w1024_c4",
    "w1280_c4",
    "w1536_c2",
    "w1536_c4",
):
    path = root / arm / "eval" / f"step_{step}" / "metrics.json"
    if not path.is_file():
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    summary["arms"][arm] = {
        "metrics_path": str(path),
        "pass@1": metrics["ARC/pass@1"],
        "pass@2": metrics["ARC/pass@2"],
        "pass@5": metrics["ARC/pass@5"],
        "pass@10": metrics["ARC/pass@10"],
        "pass@100": metrics["ARC/pass@100"],
        "pass@1000": metrics["ARC/pass@1000"],
        "arc15_pass@1": metrics["ARC/arc15_hard100/pass@1"],
        "arc2_pass@1": metrics["ARC/arc2_holdout30/pass@1"],
        "dense_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
    }
temporary = root / ".summary.json.tmp"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(root / "summary.json")
PY
}

run_arm() {
  local arm="$1"
  arm_settings "$arm"
  mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"

  if validate_metrics; then
    echo "[scaling] arm=$arm already complete metrics=$METRICS"
    write_summary
    return
  fi

  if validate_pretraining; then
    echo "[scaling] arm=$arm reusing pretraining=$SOURCE_CHECKPOINT"
  else
    if [[ -e "$SOURCE_CHECKPOINT" ]]; then
      echo "[scaling] arm=$arm has an invalid pretraining checkpoint" >&2
      exit 1
    fi
    echo "[scaling] arm=$arm starting pretraining width=$WIDTH cycles=$CYCLES steps=$PRETRAIN_STEPS batch=$PRETRAIN_BATCH_SIZE"
    env \
      ROOT_DIR="$ROOT_DIR" \
      PYTHON_BIN="$PYTHON_BIN" \
      DRM_REMOTE_BASE="$REMOTE_BASE" \
      DRM_DATASET_DIR="$DATASET_DIR" \
      DRM_TOTAL_FAMILIES=2400000 \
      DRM_SEED=42 \
      DRM_RUN_ID="$RUN_ID" \
      DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
      DRM_GLOBAL_BATCH_SIZE="$PRETRAIN_BATCH_SIZE" \
      DRM_MAX_STEPS="$PRETRAIN_STEPS" \
      DRM_EPOCHS=1 \
      DRM_CHECKPOINT_INTERVAL=5000 \
      DRM_CONFIG_NAME="$PRETRAIN_CONFIG" \
      WANDB_RUN_ID="$RUN_ID" \
      WANDB_RESUME=allow \
      bash "$ROOT_DIR/scripts/run_pretrain_80_15_5.sh"
    validate_pretraining
  fi

  if validate_adaptation; then
    echo "[scaling] arm=$arm reusing adaptation=$ADAPTED_CHECKPOINT"
  else
    if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
      echo "[scaling] arm=$arm has invalid adaptation artifacts" >&2
      exit 1
    fi
    mkdir -p "$ADAPT_DIR"
    echo "[scaling] arm=$arm starting TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_scaling/$arm/ttt" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$EVAL_CONFIG" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$EVAL_DATA_PATH" \
        --output-dir "$ADAPT_DIR" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every 100 \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation
  fi

  echo "[scaling] arm=$arm starting AIRV-1000 batch=$EVAL_BATCH_SIZE"
  mkdir -p "$EVAL_DIR"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_scaling/$arm/eval" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$EVAL_CONFIG" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$EVAL_DIR" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$EVAL_DATA_PATH]" \
      "data_paths_test=[$EVAL_DATA_PATH]"
  validate_metrics
  printf '%s\n' "$METRICS" > "$GROUP_ROOT/$arm/final_metrics_path.txt"
  touch "$CLAIM_ROOT/$arm/done"
  write_summary
  echo "[scaling] arm=$arm complete metrics=$METRICS"
}

for required in "$DATASET_DIR" "$EVAL_DATA_PATH"; do
  if [[ ! -d "$required" ]]; then
    echo "[scaling] required dataset is missing: $required" >&2
    exit 1
  fi
done
if [[ ! "$MAX_ARMS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[scaling] DRM_MAX_ARMS_PER_WORKER must be a positive integer" >&2
  exit 1
fi

completed_by_worker=0
for arm in $ARM_ORDER; do
  arm_settings "$arm"
  if validate_metrics; then
    echo "[scaling] arm=$arm already complete; skipping claim"
    continue
  fi
  if ! mkdir "$CLAIM_ROOT/$arm" 2>/dev/null; then
    echo "[scaling] arm=$arm claimed by another worker"
    continue
  fi
  {
    echo "host=$(hostname)"
    echo "pid=$$"
    echo "claimed_at=$(date -Is)"
  } > "$CLAIM_ROOT/$arm/owner.txt"
  run_arm "$arm"
  completed_by_worker=$((completed_by_worker + 1))
  if (( completed_by_worker >= MAX_ARMS )); then
    break
  fi
done

write_summary
echo "[scaling] worker complete host=$(hostname) arms=$completed_by_worker summary=$GROUP_ROOT/summary.json"
