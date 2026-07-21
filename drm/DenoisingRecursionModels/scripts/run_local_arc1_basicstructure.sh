#!/usr/bin/env bash
set -euo pipefail

# Matched zero-pretraining basic-structure auxiliary versus the completed
# reconstruction-only 4k control on the leakage-safe ARC-AGI-1 easy suite.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_basicstructure/step_0}"
CONTROL_SUMMARY="${DRM_CONTROL_SUMMARY:-$ROOT_DIR/results/local_arc1_easy_changemap_ttt4k_airv32_seed42/summary.json}"
RUN_CONTROL="${DRM_RUN_CONTROL:-0}"
CONTROL_SOURCE="${DRM_CONTROL_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control/step_0}"
CONTROL_CONFIG_NAME="${DRM_CONTROL_CONFIG_NAME:-cfg_local_arc1_easy_support_eval}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_basicstructure_ttt4k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
CONTROL_ADAPT_ROOT="${DRM_CONTROL_ADAPT_ROOT:-$ADAPT_ROOT-control}"
CONTROL_GROUP_ROOT="${DRM_CONTROL_GROUP_ROOT:-$GROUP_ROOT-control}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-4000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-4200}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_eval_basicstructure}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

if [[ "$RUN_CONTROL" == "1" ]]; then
  mkdir -p "$CONTROL_GROUP_ROOT" "$CONTROL_ADAPT_ROOT"
  control_report="$CONTROL_ADAPT_ROOT/finetune_report.json"
  control_checkpoint="$CONTROL_ADAPT_ROOT/step_${TTT_STEPS}"
  control_metrics="$CONTROL_GROUP_ROOT/step_${TTT_STEPS}/metrics.json"
  if [[ ! -s "$control_metrics" ]]; then
    if [[ ! -s "$control_report" ]]; then
      echo "[local-basicstructure] matched control TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE"
      env -u DISABLE_COMPILE \
        PYTHONPATH="$ROOT_DIR" \
        TORCHINDUCTOR_CACHE_DIR="$CONTROL_GROUP_ROOT/compile_cache/ttt" \
        "$PYTHON_BIN" finetune_checkpoint.py \
          --config-name "$CONTROL_CONFIG_NAME" \
          --checkpoint "$CONTROL_SOURCE" \
          --data-path "$DATA_PATH" \
          --output-dir "$CONTROL_ADAPT_ROOT" \
          --adapt-epochs "$TTT_EPOCHS" \
          --max-steps "$TTT_STEPS" \
          --log-every 100 \
          "global_batch_size=$TTT_BATCH_SIZE"
    fi
    echo "[local-basicstructure] matched control AIRV-32 batch=$EVAL_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$CONTROL_GROUP_ROOT/compile_cache/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$CONTROL_CONFIG_NAME" \
        --checkpoint "$control_checkpoint" \
        --output-dir "$CONTROL_GROUP_ROOT" \
        "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]"
  fi
  "$PYTHON_BIN" - "$CONTROL_SUMMARY" "$CONTROL_ADAPT_ROOT" \
    "$CONTROL_GROUP_ROOT" "$TTT_STEPS" "$METRIC_PREFIX" <<'PY'
import json
import os
from pathlib import Path
import sys

summary_path, adapt_root, group_root, steps, metric_prefix = sys.argv[1:]
summary_path = Path(summary_path)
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
row = {
    "branch": "control",
    "ttt_steps": steps,
    "ttt_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
    "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
    **{
        f"pass_at_{k}": metrics[f"ARC/{metric_prefix}/pass@{k}"]
        for k in (1, 2, 5, 10, 32)
    },
    "cell_accuracy": metrics["all"]["accuracy"],
    "correct_candidate_ranks": [
        query["correct_rank"]
        for query in diagnostics["queries"]
        if query["correct_rank"] is not None
    ],
}
summary = {
    "format_version": 1,
    "experiment": f"matched_control_{metric_prefix}",
    "rows": [row],
}
summary_path.parent.mkdir(parents=True, exist_ok=True)
temporary = summary_path.with_name(f"{summary_path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, summary_path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
fi

"$PYTHON_BIN" - "$SOURCE" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
assert path.is_file(), path
payload = torch.load(path, map_location="cpu", weights_only=False)
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert payload["initialization"]["architecture"] == "control_basicstructure"
assert int(payload["initialization"]["pretraining_examples"]) == 0
arch = payload["config"]["arch"]
assert arch["basic_structure_aux"] is True
assert arch["change_map_aux"] is False
assert arch["support_diffmap"] is False
assert arch["support_pooling"] == "mean"
assert int(arch["puzzle_emb_ndim"]) == 0
PY

validate_adaptation() {
  [[ -s "$ADAPT_ROOT/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_ROOT/finetune_report.json" "$SOURCE" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, steps, batch = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(report["source"]["payload"]["total_steps"]) == 0
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
config = adaptation["config"]
assert config["arch"]["basic_structure_aux"] is True
assert float(config["basic_structure_aux_weight"]) == 0.05
assert int(config["basic_structure_aux_warmup_steps"]) == 400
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
  echo "[local-basicstructure] already complete"
else
  if validate_adaptation; then
    echo "[local-basicstructure] reusing adaptation"
  else
    if [[ -e "$ADAPT_ROOT/finetune_report.json" || -e "$ADAPT_ROOT/step_${TTT_STEPS}" ]]; then
      echo "[local-basicstructure] invalid adaptation: $ADAPT_ROOT" >&2
      exit 1
    fi
    echo "[local-basicstructure] TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE"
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
        --log-every 100 \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation
  fi

  echo "[local-basicstructure] AIRV-32 batch=$EVAL_BATCH_SIZE"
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

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$CONTROL_SUMMARY" \
  "$TTT_STEPS" "$METRIC_PREFIX" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root, adapt_root, control_summary, steps, metric_prefix = sys.argv[1:]
group_root = Path(group_root)
adapt_root = Path(adapt_root)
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
control_rows = json.loads(
    Path(control_summary).read_text(encoding="utf-8")
)["rows"]
control = next(row for row in control_rows if row["branch"] == "control")
metrics = evaluation["metrics"]
candidate = {
    "branch": "control_basicstructure",
    "ttt_steps": steps,
    "ttt_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
    "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
    **{
        f"pass_at_{k}": metrics[f"ARC/{metric_prefix}/pass@{k}"]
        for k in (1, 2, 5, 10, 32)
    },
    "cell_accuracy": metrics["all"]["accuracy"],
    "correct_candidate_ranks": [
        query["correct_rank"]
        for query in diagnostics["queries"]
        if query["correct_rank"] is not None
    ],
}
summary = {
    "format_version": 1,
    "experiment": "target_independent_basic_structure_vs_matched_control",
    "candidate": candidate,
    "control": control,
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

echo "[local-basicstructure] complete summary=$GROUP_ROOT/summary.json"
