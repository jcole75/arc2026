#!/usr/bin/env bash
set -euo pipefail

# Compare the target-independent change-map auxiliary with the already-complete
# matched control on the disjoint, query-blind ARC-AGI-1 easy suite.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_changemap/step_0}"
CONTROL_SUMMARY="${DRM_CONTROL_SUMMARY:-$ROOT_DIR/results/local_arc1_easy_next_support_confirm_ttt2k_airv32_seed42/summary.json}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_next_changemap_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2100}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_next_support_eval_changemap}"
METRIC_PREFIX="${DRM_METRIC_PREFIX:-arc1_easy_next}"
CHANGE_WEIGHT="${DRM_CHANGE_MAP_AUX_WEIGHT:-0.15}"
CHANGE_WARMUP="${DRM_CHANGE_MAP_AUX_WARMUP_STEPS:-200}"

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
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert payload["initialization"]["architecture"] == "control_changemap"
assert int(payload["initialization"]["pretraining_examples"]) == 0
arch = payload["config"]["arch"]
assert arch["change_map_aux"] is True
assert arch["support_diffmap"] is False
assert arch["support_pooling"] == "mean"
assert int(arch["puzzle_emb_ndim"]) == 0
PY
}

validate_adaptation() {
  local report="$ADAPT_ROOT/finetune_report.json"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" "$CHANGE_WEIGHT" "$CHANGE_WARMUP" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, steps, batch, weight, warmup = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(report["source"]["payload"]["total_steps"]) == 0
assert int(report["adaptation"]["optimizer_steps"]) == int(steps)
assert int(report["adaptation"]["global_batch_size"]) == int(batch)
config = report["adaptation"]["config"]
assert config["arch"]["change_map_aux"] is True
assert float(config["change_map_aux_weight"]) == float(weight)
assert int(config["change_map_aux_warmup_steps"]) == int(warmup)
assert Path(report["adaptation"]["checkpoint"]).is_file()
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

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
prefix = sys.argv[3]
metrics = payload["metrics"]
for k in (1, 2, 5, 10, 32):
    assert math.isfinite(float(metrics[f"ARC/{prefix}/pass@{k}"]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

validate_source

if validate_metrics; then
  echo "[local-changemap] already complete"
else
  if validate_adaptation; then
    echo "[local-changemap] reusing adaptation=$ADAPT_ROOT/step_${TTT_STEPS}"
  else
    if [[ -e "$ADAPT_ROOT/finetune_report.json" || -e "$ADAPT_ROOT/step_${TTT_STEPS}" ]]; then
      echo "[local-changemap] invalid existing adaptation: $ADAPT_ROOT" >&2
      exit 1
    fi
    echo "[local-changemap] TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$CONFIG_NAME" \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$DATA_PATH" \
        --output-dir "$ADAPT_ROOT" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation
  fi

  echo "[local-changemap] AIRV-32 batch=$EVAL_BATCH_SIZE"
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
evaluation = json.loads(
    (group_root / f"step_{steps}" / "metrics.json").read_text(encoding="utf-8")
)
report = json.loads(
    (adapt_root / "finetune_report.json").read_text(encoding="utf-8")
)
baseline_rows = json.loads(
    Path(control_summary).read_text(encoding="utf-8")
)["rows"]
control = next(row for row in baseline_rows if row["branch"] == "control")
metrics = evaluation["metrics"]
candidate = {
    "branch": "control_changemap",
    "ttt_steps": steps,
    "ttt_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    **{
        f"pass_at_{k}": metrics[f"ARC/{metric_prefix}/pass@{k}"]
        for k in (1, 2, 5, 10, 32)
    },
    "cell_accuracy": metrics["all"]["accuracy"],
    "metrics_path": str(group_root / f"step_{steps}" / "metrics.json"),
}
summary = {
    "format_version": 1,
    "experiment": f"target_independent_changemap_vs_matched_control_{metric_prefix}",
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

echo "[local-changemap] complete summary=$GROUP_ROOT/summary.json"
