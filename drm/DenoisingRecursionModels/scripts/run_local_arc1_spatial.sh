#!/usr/bin/env bash
set -euo pipefail

# Zero-pretraining 2-D SpatialConvSwiGLU screen. The control is supplied as a
# completed summary so the local GPU only spends time on the new candidate.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_spatial/step_0}"
CONTROL_SUMMARY="${DRM_CONTROL_SUMMARY:-$ROOT_DIR/results/local_arc1_easy_changemap_ttt4k_airv32_seed42/summary.json}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_spatial_ttt4k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_eval_spatial}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-4000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-4200}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
VARIANT_NAME="${DRM_VARIANT_NAME:-control_spatial}"
VARIANT_MODE="${DRM_VARIANT_MODE:-spatial}"
EXPERIMENT_NAME="${DRM_EXPERIMENT_NAME:-spatial_convswiglu_vs_completed_control}"
LOG_PREFIX="${DRM_LOG_PREFIX:-local-spatial}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

"$PYTHON_BIN" - "$SOURCE" "$VARIANT_NAME" "$VARIANT_MODE" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
variant_name, variant_mode = sys.argv[2:]
assert path.is_file(), path
payload = torch.load(path, map_location="cpu", weights_only=False)
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert payload["initialization"]["architecture"] == variant_name
assert int(payload["initialization"]["pretraining_examples"]) == 0
arch = payload["config"]["arch"]
if variant_mode == "spatial":
    assert arch["spatial_mlp"] is True
    assert int(arch["spatial_mlp_kernel_size"]) == 3
    assert arch.get("support_prefix_memory", False) is False
elif variant_mode == "prefixmemory":
    assert arch["support_prefix_memory"] is True
    assert arch.get("spatial_mlp", False) is False
elif variant_mode == "recurrent_conditioning":
    assert arch["recurrent_conditioning"] is True
    assert arch.get("support_prefix_memory", False) is False
    assert arch.get("spatial_mlp", False) is False
else:
    raise AssertionError(f"unknown variant mode: {variant_mode}")
assert arch["support_context"] is True
assert arch["support_diffmap"] is False
assert arch["support_pooling"] == "mean"
assert int(arch["puzzle_emb_ndim"]) == 0
PY

validate_adaptation() {
  [[ -s "$ADAPT_ROOT/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_ROOT/finetune_report.json" "$SOURCE" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" "$VARIANT_MODE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, steps, batch, variant_mode = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(report["source"]["payload"]["total_steps"]) == 0
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
arch = adaptation["config"]["arch"]
if variant_mode == "spatial":
    assert arch["spatial_mlp"] is True
    assert int(arch["spatial_mlp_kernel_size"]) == 3
elif variant_mode == "prefixmemory":
    assert arch["support_prefix_memory"] is True
    assert arch.get("spatial_mlp", False) is False
elif variant_mode == "recurrent_conditioning":
    assert arch["recurrent_conditioning"] is True
    assert arch.get("support_prefix_memory", False) is False
    assert arch.get("spatial_mlp", False) is False
else:
    raise AssertionError(f"unknown variant mode: {variant_mode}")
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  local metrics="$GROUP_ROOT/step_${TTT_STEPS}/metrics.json"
  local checkpoint="$ADAPT_ROOT/step_${TTT_STEPS}"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$checkpoint" "$METRIC_PREFIX" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
metric_prefix = sys.argv[3]
metrics = payload["metrics"]
for k in (1, 2, 5, 10, 32):
    assert math.isfinite(float(metrics[f"ARC/{metric_prefix}/pass@{k}"]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
assert (
    path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
).is_file()
PY
}

if validate_metrics; then
  echo "[$LOG_PREFIX] already complete"
else
  if validate_adaptation; then
    echo "[$LOG_PREFIX] reusing adaptation"
  else
    if [[ -e "$ADAPT_ROOT/finetune_report.json" || -e "$ADAPT_ROOT/step_${TTT_STEPS}" ]]; then
      echo "[$LOG_PREFIX] invalid adaptation: $ADAPT_ROOT" >&2
      exit 1
    fi
    echo "[$LOG_PREFIX] TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$CONFIG_NAME" \
        --checkpoint "$SOURCE" \
        --data-path "$DATA_PATH" \
        --output-dir "$ADAPT_ROOT" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation
  fi

  echo "[$LOG_PREFIX] AIRV-32 batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPT_ROOT/step_${TTT_STEPS}" \
      --output-dir "$GROUP_ROOT" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics
fi

"$PYTHON_BIN" - "$CONTROL_SUMMARY" "$ADAPT_ROOT" "$GROUP_ROOT" \
  "$TTT_STEPS" "$METRIC_PREFIX" "$VARIANT_NAME" "$EXPERIMENT_NAME" <<'PY'
import json
import os
from pathlib import Path
import sys

(
    control_path,
    adapt_root,
    group_root,
    steps,
    metric_prefix,
    variant_name,
    experiment_name,
) = sys.argv[1:]
control_payload = json.loads(Path(control_path).read_text(encoding="utf-8"))
control_rows = control_payload.get("rows")
if control_rows is None:
    control_rows = [control_payload["control"]]
control = next(row for row in control_rows if row["branch"] == "control")

adapt_root = Path(adapt_root)
group_root = Path(group_root)
steps = int(steps)
report = json.loads(
    (adapt_root / "finetune_report.json").read_text(encoding="utf-8")
)
evaluation = json.loads(
    (group_root / f"step_{steps}" / "metrics.json").read_text(encoding="utf-8")
)
diagnostics = json.loads(
    (
        group_root
        / f"step_{steps}"
        / "evaluators"
        / "ARC"
        / "candidate_diagnostics.json"
    ).read_text(encoding="utf-8")
)
metrics = evaluation["metrics"]
candidate = {
    "branch": variant_name,
    "ttt_steps": steps,
    "ttt_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
    "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
    **{
        f"pass_at_{k}": metrics[f"ARC/{metric_prefix}/pass@{k}"]
        for k in (1, 2, 5, 10, 32)
    },
    "cell_accuracy": metrics["all"]["accuracy"],
    "correct_candidates": [
        {
            "task_name": query["task_name"],
            "rank": query["correct_rank"],
            "candidate_count": query["candidate_count"],
        }
        for query in diagnostics["queries"]
        if query["correct_rank"] is not None
    ],
}
summary = {
    "format_version": 1,
    "experiment": experiment_name,
    "control_source": str(Path(control_path)),
    "control": control,
    "candidate": candidate,
    "delta": {
        **{
            f"pass_at_{k}": candidate[f"pass_at_{k}"] - control[f"pass_at_{k}"]
            for k in (1, 2, 5, 10, 32)
        },
        "cell_accuracy": candidate["cell_accuracy"] - control["cell_accuracy"],
    },
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[$LOG_PREFIX] complete summary=$GROUP_ROOT/summary.json"
