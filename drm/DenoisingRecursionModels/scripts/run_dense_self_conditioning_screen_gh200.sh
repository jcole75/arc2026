#!/usr/bin/env bash
set -euo pipefail

# Inference-only screen for preserving the previous clean-token distribution
# at cells that remain masked between DRM denoising calls. Every arm uses the
# same checkpoint, AIRV views, batch, and evaluation seed. Weight zero is the
# exact historical discrete-remasking control.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
CHECKPOINT="${DRM_SELF_CONDITIONING_CHECKPOINT:-$ROOT_DIR/results/clockfilm_memory_architecture_screen_20260728/mechanics/arc1easy24_b88_seed0_memory_v1/dense/step_1000}"
DATA_PATH="${DRM_SELF_CONDITIONING_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_SELF_CONDITIONING_OUTPUT_ROOT:-$ROOT_DIR/results/dense_self_conditioning_screen_20260729}"
CONFIG_NAME="${DRM_SELF_CONDITIONING_CONFIG_NAME:-cfg_local_arc1_easy_support_eval_w512_c2}"
EVAL_BATCH="${DRM_SELF_CONDITIONING_EVAL_BATCH:-256}"
STEP="${DRM_SELF_CONDITIONING_STEP:-1000}"
EVAL_SEED="${DRM_SELF_CONDITIONING_EVAL_SEED:-1000}"
SPECS="${DRM_SELF_CONDITIONING_SPECS:-control:0:1.0 w0125_t100:0.125:1.0 w025_t100:0.25:1.0 w050_t100:0.5:1.0 w100_t100:1.0:1.0 w025_t075:0.25:0.75 w050_t075:0.5:0.75}"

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
  IFS=: read -r name weight temperature <<<"$spec"
  output_dir="$OUTPUT_ROOT/$name"
  metrics="$output_dir/step_$STEP/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[self-conditioning] reuse $name"
    continue
  fi
  if [[ -e "$output_dir" ]]; then
    echo "Refusing incomplete self-conditioning namespace: $output_dir" >&2
    exit 1
  fi
  echo "[self-conditioning] name=$name weight=$weight temperature=$temperature"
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
    "+eval_drm_self_conditioning_weight=$weight" \
    "+eval_drm_self_conditioning_temperature=$temperature" \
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
    name, weight, temperature = spec.split(":")
    step_root = root / name / f"step_{step}"
    payload = json.loads((step_root / "metrics.json").read_text())
    metrics = payload["metrics"]
    aggregate = metrics.get("all", {})
    lm_loss = metrics.get("all/lm_loss", aggregate.get("lm_loss"))
    if lm_loss is None:
        raise KeyError(f"missing all LM loss in {step_root / 'metrics.json'}")
    predictions = torch.load(
        step_root / "predictions" / "all_preds.pt",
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
            "weight": float(weight),
            "temperature": float(temperature),
            "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
            "mean_cell_accuracy": per_view_accuracy[valid_views].mean().item(),
            "lm_loss": lm_loss,
            "pass_at_1": metrics["ARC/pass@1"],
            "pass_at_2": metrics["ARC/pass@2"],
            "pass_at_32": metrics["ARC/pass@32"],
            "metrics": str(step_root / "metrics.json"),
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
    json.dumps(rows, indent=2, sort_keys=True) + "\n"
)
print(summary.read_text(), end="")
PY
