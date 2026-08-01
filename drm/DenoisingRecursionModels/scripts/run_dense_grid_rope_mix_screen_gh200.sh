#!/usr/bin/env bash
set -euo pipefail

# Inference-only screen for the strength of the fixed separable 2-D RoPE prior.
# Mix zero is the exact historical 1-D dense model; mix one is full row/column
# geometry. No arm adds parameters or changes candidate sampling.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
CHECKPOINT="${DRM_GRID_MIX_CHECKPOINT:-$ROOT_DIR/results/clockfilm_memory_architecture_screen_20260728/mechanics/arc1easy24_b88_seed0_memory_v1/dense/step_1000}"
DATA_PATH="${DRM_GRID_MIX_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_GRID_MIX_OUTPUT_ROOT:-$ROOT_DIR/results/dense_grid_rope_mix_screen_20260728}"
CONFIG_NAME="${DRM_GRID_MIX_CONFIG_NAME:-cfg_local_arc1_easy_support_w512_c2_dense_grid_rope_eval}"
EVAL_BATCH="${DRM_GRID_MIX_EVAL_BATCH:-256}"
STEP="${DRM_GRID_MIX_STEP:-1000}"
EVAL_SEED="${DRM_GRID_MIX_EVAL_SEED:-1000}"
SPECS="${DRM_GRID_MIX_SPECS:-mix000:0.0:raw:1.0 mix010:0.1:raw:1.0 mix025:0.25:raw:1.0 mix050:0.5:raw:1.0 mix075:0.75:raw:1.0 mix100:1.0:raw:1.0}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python is not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -s "$CHECKPOINT" ]]; then
  echo "Checkpoint is missing: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "Dataset is incomplete: $DATA_PATH" >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT"
for spec in $SPECS; do
  IFS=: read -r name mix mode amplitude_power <<<"$spec"
  mode="${mode:-raw}"
  amplitude_power="${amplitude_power:-1.0}"
  output_dir="$OUTPUT_ROOT/$name"
  metrics="$output_dir/step_$STEP/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[grid-mix] reuse $name"
    continue
  fi
  if [[ -e "$output_dir" ]]; then
    echo "Refusing incomplete grid-mix namespace: $output_dir" >&2
    exit 1
  fi
  echo "[grid-mix] name=$name mix=$mix mode=$mode amplitude_power=$amplitude_power"
  "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
    --config-name "$CONFIG_NAME" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$output_dir" \
    --step "$STEP" \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$DATA_PATH]" \
    "data_paths_test=[$DATA_PATH]" \
    "eval_seed=$EVAL_SEED" \
    "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
    "arch.dense_grid_rope_fixed_mix=$mix" \
    "arch.dense_grid_rope_fixed_mode=$mode" \
    "arch.dense_grid_rope_fixed_amplitude_power=$amplitude_power" \
    "++disable_compile=true" \
    >"$OUTPUT_ROOT/$name.log" 2>&1
done

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$STEP" "$SPECS" <<'PY'
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import torch


root = Path(sys.argv[1])
step = int(sys.argv[2])
specs = sys.argv[3].split()
rows = []
for spec in specs:
    parts = spec.split(":")
    name, mix = parts[:2]
    mode = parts[2] if len(parts) >= 3 else "raw"
    amplitude_power = float(parts[3]) if len(parts) >= 4 else 1.0
    metrics_path = root / name / f"step_{step}" / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    aggregate = metrics["all"]
    predictions = torch.load(
        metrics_path.parent / "predictions" / "all_preds.pt",
        map_location="cpu",
        weights_only=False,
    )
    labels = predictions["labels"]
    preds = predictions["preds"]
    valid = labels != -100
    valid_views = predictions["puzzle_identifiers"] != 0
    per_view_accuracy = (
        ((preds == labels) & valid).sum(dim=1).to(torch.float32)
        / valid.sum(dim=1).clamp_min(1)
    )
    rows.append(
        {
            "arm": name,
            "fixed_mix": float(mix),
            "fixed_mode": mode,
            "amplitude_power": amplitude_power,
            "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
            "mean_cell_accuracy": (
                per_view_accuracy[valid_views].mean().item()
            ),
            "lm_loss": aggregate["lm_loss"],
            "pass_at_1": metrics["ARC/pass@1"],
            "pass_at_2": metrics["ARC/pass@2"],
            "pass_at_32": metrics["ARC/pass@32"],
            "metrics": str(metrics_path),
        }
    )

fields = list(rows[0])
summary = root / "summary.tsv"
temporary = summary.with_suffix(".tsv.tmp")
with temporary.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
temporary.replace(summary)
(root / "summary.json").write_text(
    json.dumps(rows, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(summary.read_text(), end="")
PY
