#!/usr/bin/env bash
set -euo pipefail

# One-GH200 sequential queue:
#   1. w768 c4, fully token-tied, trained from scratch
#   2. w768 c1/c2 and w1536 c1, fully token-tied, trained from scratch
#   3. w768 c4 diffmap, identity-preserving transfer from the untied checkpoint
# Every arm receives matched TTT-20k and AIRV-1000 evaluation.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
GROUP_ID="${DRM_GROUP_ID:-drm_tied_scaling_then_diffmap_20kpre_20kttt_airv1000_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
DATASET_DIR="${DRM_DATASET_DIR:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
CONTROL_GROUP="${DRM_CONTROL_GROUP:-drm_support_scaling_20kpre_20kttt_airv1000_20260719}"
DIFFMAP_PARENT="${DRM_DIFFMAP_PARENT:-$REMOTE_BASE/checkpoints/$CONTROL_GROUP/pretrain/w768_c4/step_20000}"

PRETRAIN_STEPS="${DRM_PRETRAIN_STEPS:-20000}"
PRETRAIN_BATCH_SIZE="${DRM_PRETRAIN_BATCH_SIZE:-128}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-2048}"
ARM_ORDER="${DRM_ARM_ORDER:-w768_c1_tied w768_c2_tied w768_c4_tied w1536_c1_tied diffmap_w768_c4}"

mkdir -p "$GROUP_ROOT"
exec > >(tee -a "$GROUP_ROOT/worker_$(hostname).log") 2>&1
echo "[queue] host=$(hostname) arms=$ARM_ORDER"
echo "[queue] pretrain=${PRETRAIN_STEPS}x${PRETRAIN_BATCH_SIZE} ttt=${TTT_STEPS}x${TTT_BATCH_SIZE} airv_batch=$EVAL_BATCH_SIZE"

arm_settings() {
  local arm="$1"
  case "$arm" in
    w768_c1_tied)
      WIDTH=768
      CYCLES=1
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w768_c1_token_tied
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_c1_token_tied_eval
      MODE=tied_pretrain
      ;;
    w768_c2_tied)
      WIDTH=768
      CYCLES=2
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w768_c2_token_tied
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_c2_token_tied_eval
      MODE=tied_pretrain
      ;;
    w768_c4_tied)
      WIDTH=768
      CYCLES=4
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w768_c4_token_tied
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_c4_token_tied_eval
      MODE=tied_pretrain
      ;;
    w1536_c1_tied)
      WIDTH=1536
      CYCLES=1
      PRETRAIN_CONFIG=cfg_pretrain_support_idfree_w1536_c1_token_tied
      EVAL_CONFIG=cfg_full_ttt_airv_support_w1536_c1_token_tied_eval
      MODE=tied_pretrain
      ;;
    diffmap_w768_c4)
      WIDTH=768
      CYCLES=4
      PRETRAIN_CONFIG=
      EVAL_CONFIG=cfg_full_ttt_airv_support_w768_c4_diffmap_eval
      MODE=diffmap_transfer
      ;;
    *)
      echo "[queue] unknown arm=$arm" >&2
      return 1
      ;;
  esac
  RUN_ID="${GROUP_ID}_${arm}_pretrain"
  RUN_ROOT="$GROUP_ROOT/$arm/pretrain"
  SOURCE_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/sources/$arm"
  SOURCE_CHECKPOINT="$SOURCE_DIR/step_${PRETRAIN_STEPS}"
  ADAPT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted/$arm"
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_${TTT_STEPS}"
  EVAL_DIR="$GROUP_ROOT/$arm/eval"
  METRICS="$EVAL_DIR/step_${TTT_STEPS}/metrics.json"
}

validate_source() {
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_DIR/all_config.yaml" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$SOURCE_DIR/all_config.yaml" \
    "$WIDTH" "$CYCLES" "$MODE" \
    "$PRETRAIN_STEPS" 2>/dev/null <<'PY'
import sys
import torch
import yaml

path, config_path, width, cycles, mode, steps = sys.argv[1:]
payload = torch.load(path, map_location="cpu", weights_only=False)
assert int(payload["step"]) == int(steps)
assert int(payload["total_steps"]) == int(steps)
with open(config_path, encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
arch = config["arch"]
assert int(arch["hidden_size"]) == int(width)
assert int(arch["L_cycles"]) == int(cycles)
assert bool(config["support_context"]) is True
state = payload["model_state_dict"]

def find(suffix):
    matches = [value for key, value in state.items() if key.endswith(suffix)]
    assert len(matches) == 1, suffix
    return matches[0]

if mode == "tied_pretrain":
    assert arch["token_weight_sharing"] == "input_label_output"
    x = find("embed_tokens.embedding_weight")
    y = find("embed_tokens_labels.embedding_weight")
    z = find("lm_head.weight")
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    torch.testing.assert_close(x, z, rtol=0, atol=0)
else:
    assert arch["support_diffmap"] is True
    assert payload["stage"] == "pretrained_support_variant_initialization"
    expanded = payload["initialization"]["expanded_zero_channel_tensors"]
    assert len(expanded) == 1
    assert expanded[0].endswith("support_encoder.pair_encoder.0.weight")
PY
}

validate_adaptation() {
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" && -s "$ADAPTED_CHECKPOINT" ]] || return 1
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$WIDTH" "$CYCLES" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" "$MODE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, width, cycles, steps, batch, mode = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == int(width)
assert int(config["arch"]["L_cycles"]) == int(cycles)
if mode == "tied_pretrain":
    assert config["arch"]["token_weight_sharing"] == "input_label_output"
else:
    assert config["arch"]["support_diffmap"] is True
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
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10",
            "ARC/pass@100", "ARC/pass@1000",
            "ARC/arc2_holdout30/pass@1", "ARC/arc15_hard100/pass@1"):
    assert math.isfinite(float(metrics[key]))
PY
}

prepare_source() {
  local arm="$1"
  if validate_source; then
    echo "[queue] arm=$arm reusing source=$SOURCE_CHECKPOINT"
    return
  fi
  if [[ -e "$SOURCE_DIR" ]]; then
    echo "[queue] invalid partial source directory=$SOURCE_DIR" >&2
    exit 1
  fi

  if [[ "$MODE" == tied_pretrain ]]; then
    mkdir -p "$RUN_ROOT" "$SOURCE_DIR"
    echo "[queue] arm=$arm starting from-scratch tied pretraining"
    env \
      ROOT_DIR="$ROOT_DIR" \
      PYTHON_BIN="$PYTHON_BIN" \
      DRM_REMOTE_BASE="$REMOTE_BASE" \
      DRM_DATASET_DIR="$DATASET_DIR" \
      DRM_TOTAL_FAMILIES=2400000 \
      DRM_SEED=42 \
      DRM_RUN_ID="$RUN_ID" \
      DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$SOURCE_DIR" \
      DRM_GLOBAL_BATCH_SIZE="$PRETRAIN_BATCH_SIZE" \
      DRM_MAX_STEPS="$PRETRAIN_STEPS" \
      DRM_EPOCHS=1 \
      DRM_CHECKPOINT_INTERVAL=5000 \
      DRM_CONFIG_NAME="$PRETRAIN_CONFIG" \
      WANDB_RUN_ID="$RUN_ID" \
      WANDB_RESUME=allow \
      bash "$ROOT_DIR/scripts/run_pretrain_80_15_5.sh"
  else
    [[ -s "$DIFFMAP_PARENT" ]] || {
      echo "[queue] missing diffmap parent=$DIFFMAP_PARENT" >&2
      exit 1
    }
    echo "[queue] arm=$arm creating identity-preserving diffmap transfer"
    DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" \
      "$ROOT_DIR/initialize_support_variant_from_checkpoint.py" \
        --allow-pretrained \
        --seed 42 \
        --source-checkpoint "$DIFFMAP_PARENT" \
        --data-path "$EVAL_DATA_PATH" \
        --output-dir "$SOURCE_DIR" \
        --config-name "$EVAL_CONFIG" \
        --variant-name "$arm" \
        --global-batch-size "$TTT_BATCH_SIZE"
  fi
  validate_source
}

run_arm() {
  local arm="$1"
  arm_settings "$arm"
  if validate_metrics; then
    echo "[queue] arm=$arm already complete metrics=$METRICS"
    return
  fi
  prepare_source "$arm"

  if validate_adaptation; then
    echo "[queue] arm=$arm reusing adaptation=$ADAPTED_CHECKPOINT"
  else
    if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
      echo "[queue] invalid partial adaptation=$ADAPT_DIR" >&2
      exit 1
    fi
    mkdir -p "$ADAPT_DIR"
    echo "[queue] arm=$arm starting TTT-$TTT_STEPS"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_tied_diffmap/$arm/ttt" \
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

  mkdir -p "$EVAL_DIR"
  echo "[queue] arm=$arm starting AIRV-1000"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_tied_diffmap/$arm/eval" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$EVAL_CONFIG" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$EVAL_DIR" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$EVAL_DATA_PATH]" \
      "data_paths_test=[$EVAL_DATA_PATH]"
  validate_metrics
  echo "[queue] arm=$arm complete metrics=$METRICS"
}

for arm in $ARM_ORDER; do
  run_arm "$arm"
done
echo "[queue] all arms complete"
