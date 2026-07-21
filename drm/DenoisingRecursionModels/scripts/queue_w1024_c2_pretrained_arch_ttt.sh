#!/usr/bin/env bash
set -euo pipefail

# Transfer the two strongest local architecture conditions onto the completed
# pretrained w1024_c2 checkpoint, then run matched TTT-20k and AIRV-1000.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
SOURCE_GROUP="${DRM_SOURCE_GROUP:-drm_support_c2_widths_20kpre_20kttt_airv1000_20260720}"
GROUP_ID="${DRM_GROUP_ID:-drm_w1024_c2_pretrained_arch_ttt20k_airv1000_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/$SOURCE_GROUP/pretrain/w1024_c2/step_20000}"
CONTROL_METRICS="${DRM_CONTROL_METRICS:-$REMOTE_BASE/runs/$SOURCE_GROUP/w1024_c2/eval/step_20000/metrics.json}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$REMOTE_BASE/checkpoints/$GROUP_ID/sources}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$REMOTE_BASE/checkpoints/$GROUP_ID/adapted}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
VARIANT_ORDER="${DRM_VARIANT_ORDER:-prefixmemory spatial}"

mkdir -p "$GROUP_ROOT" "$SOURCE_ROOT" "$ADAPT_ROOT"
exec > >(tee -a "$GROUP_ROOT/worker_$(hostname).log") 2>&1

variant_settings() {
  local variant="$1"
  case "$variant" in
    prefixmemory)
      CONFIG_NAME=cfg_full_ttt_airv_support_w1024_c2_prefixmemory_eval
      VARIANT_NAME=w1024_c2_prefixmemory
      EXPECTED_FLAG=support_prefix_memory
      ;;
    spatial)
      CONFIG_NAME=cfg_full_ttt_airv_support_w1024_c2_spatial_eval
      VARIANT_NAME=w1024_c2_spatial
      EXPECTED_FLAG=spatial_mlp
      ;;
    *)
      echo "[pretrained-arch] unknown variant: $variant" >&2
      return 1
      ;;
  esac
  DERIVED_DIR="$SOURCE_ROOT/$variant"
  DERIVED_CHECKPOINT="$DERIVED_DIR/step_20000"
  ADAPT_DIR="$ADAPT_ROOT/$variant"
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_${TTT_STEPS}"
  EVAL_DIR="$GROUP_ROOT/$variant/eval"
  METRICS="$EVAL_DIR/step_${TTT_STEPS}/metrics.json"
}

validate_derived_checkpoint() {
  [[ -s "$DERIVED_CHECKPOINT" \
    && -s "$DERIVED_DIR/all_config.yaml" \
    && -s "$DERIVED_DIR/initialization_manifest.json" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$DERIVED_CHECKPOINT" \
    "$EXPECTED_FLAG" "$VARIANT_NAME" 2>/dev/null <<'PY'
import sys
from pathlib import Path
import torch

source_path, candidate_path, expected_flag, variant_name = sys.argv[1:]
source = torch.load(source_path, map_location="cpu", weights_only=False)
candidate = torch.load(candidate_path, map_location="cpu", weights_only=False)
assert candidate["stage"] == "pretrained_support_variant_initialization"
assert int(candidate["step"]) == int(source["step"]) == 20000
assert int(candidate["total_steps"]) == int(source["total_steps"]) == 20000
assert candidate["optimizer_state_dicts"] == []
initialization = candidate["initialization"]
assert initialization["architecture"] == variant_name
assert initialization["parent_checkpoint"] == str(Path(source_path).resolve())
assert initialization["optimizer_state_reset"] is True
arch = candidate["config"]["arch"]
assert int(arch["hidden_size"]) == 1024
assert int(arch["L_cycles"]) == 2
assert arch[expected_flag] is True
source_state = source["model_state_dict"]
candidate_state = candidate["model_state_dict"]

def canonical(state):
    result = {}
    for key, value in state.items():
        for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        assert key not in result, key
        result[key] = value
    return result

source_state = canonical(source_state)
candidate_state = canonical(candidate_state)
for key, value in source_state.items():
    assert key in candidate_state, key
    torch.testing.assert_close(candidate_state[key], value, rtol=0, atol=0)
extras = sorted(set(candidate_state).difference(source_state))
if expected_flag == "support_prefix_memory":
    assert extras == [
        "core.support_prefix_memory.memory_tokens",
        "core.support_prefix_memory.task_scales",
    ]
    memory = candidate_state[extras[0]]
    scales = candidate_state[extras[1]]
    assert torch.count_nonzero(memory).item() == 0
    assert scales[0, 0].item() == 1
    assert torch.count_nonzero(scales[1:]).item() == 0
else:
    assert len(extras) == 2
    assert all(key.endswith(".mlp.depthwise_weight") for key in extras)
    for key in extras:
        kernel = candidate_state[key]
        expected = torch.zeros_like(kernel)
        expected[:, 0, 1, 1] = 1
        torch.testing.assert_close(kernel, expected, rtol=0, atol=0)
PY
}

validate_adaptation() {
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" && -s "$ADAPTED_CHECKPOINT" ]] || return 1
  "$PYTHON_BIN" - "$report" "$DERIVED_CHECKPOINT" "$EXPECTED_FLAG" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, expected_flag, steps, batch = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 20000
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == 1024
assert int(config["arch"]["L_cycles"]) == 2
assert config["arch"][expected_flag] is True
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
  "$PYTHON_BIN" - "$GROUP_ROOT" "$CONTROL_METRICS" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
control_path = Path(sys.argv[2])
step, ttt_batch, eval_batch = map(int, sys.argv[3:])
paths = {"control": control_path}
for variant in ("prefixmemory", "spatial"):
    path = root / variant / "eval" / f"step_{step}" / "metrics.json"
    if path.is_file():
        paths[variant] = path
rows = {}
for name, path in paths.items():
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    rows[name] = {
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
control = rows["control"]
summary = {
    "group_id": root.name,
    "protocol": {
        "source_pretraining_steps": 20000,
        "ttt_steps": step,
        "ttt_batch": ttt_batch,
        "airv_views": 1000,
        "inference_batch": eval_batch,
    },
    "arms": rows,
    "deltas_vs_control": {
        name: {
            key: row[key] - control[key]
            for key in (
                "pass@1",
                "pass@2",
                "pass@5",
                "pass@10",
                "pass@100",
                "pass@1000",
                "arc15_pass@1",
                "arc2_pass@1",
                "dense_accuracy",
            )
        }
        for name, row in rows.items()
        if name != "control"
    },
}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, root / "summary.json")
PY
}

run_variant() {
  local variant="$1"
  variant_settings "$variant"

  if validate_metrics; then
    echo "[pretrained-arch] variant=$variant already complete metrics=$METRICS"
    write_summary
    return
  fi

  if validate_derived_checkpoint; then
    echo "[pretrained-arch] variant=$variant reusing derived source=$DERIVED_CHECKPOINT"
  else
    if [[ -e "$DERIVED_DIR" ]]; then
      echo "[pretrained-arch] invalid derived source directory: $DERIVED_DIR" >&2
      exit 1
    fi
    echo "[pretrained-arch] variant=$variant deriving function-preserving source"
    PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" \
      "$ROOT_DIR/initialize_support_variant_from_checkpoint.py" \
        --allow-pretrained \
        --seed 42 \
        --source-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$EVAL_DATA_PATH" \
        --output-dir "$DERIVED_DIR" \
        --config-name "$CONFIG_NAME" \
        --variant-name "$VARIANT_NAME" \
        --global-batch-size "$TTT_BATCH_SIZE"
    validate_derived_checkpoint
  fi

  if validate_adaptation; then
    echo "[pretrained-arch] variant=$variant reusing adaptation=$ADAPTED_CHECKPOINT"
  else
    if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
      echo "[pretrained-arch] invalid adaptation directory: $ADAPT_DIR" >&2
      exit 1
    fi
    mkdir -p "$ADAPT_DIR"
    echo "[pretrained-arch] variant=$variant starting TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_pretrained_arch/$variant/ttt" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$CONFIG_NAME" \
        --checkpoint "$DERIVED_CHECKPOINT" \
        --data-path "$EVAL_DATA_PATH" \
        --output-dir "$ADAPT_DIR" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every 100 \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation
  fi

  mkdir -p "$EVAL_DIR"
  echo "[pretrained-arch] variant=$variant starting AIRV-1000 batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_drm_pretrained_arch/$variant/eval" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$EVAL_DIR" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$EVAL_DATA_PATH]" \
      "data_paths_test=[$EVAL_DATA_PATH]"
  validate_metrics
  write_summary
  echo "[pretrained-arch] variant=$variant complete metrics=$METRICS"
}

[[ -s "$SOURCE_CHECKPOINT" ]] || {
  echo "[pretrained-arch] source checkpoint missing: $SOURCE_CHECKPOINT" >&2
  exit 1
}
[[ -s "$CONTROL_METRICS" ]] || {
  echo "[pretrained-arch] control metrics missing: $CONTROL_METRICS" >&2
  exit 1
}

echo "[pretrained-arch] host=$(hostname) variants=$VARIANT_ORDER"
echo "[pretrained-arch] source=$SOURCE_CHECKPOINT"
echo "[pretrained-arch] TTT=${TTT_STEPS}x${TTT_BATCH_SIZE} AIRV-1000 batch=$EVAL_BATCH_SIZE"
write_summary
for variant in $VARIANT_ORDER; do
  run_variant "$variant"
done
touch "$GROUP_ROOT/done"
echo "[pretrained-arch] complete summary=$GROUP_ROOT/summary.json"
