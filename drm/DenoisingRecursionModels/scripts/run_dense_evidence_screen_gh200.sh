#!/usr/bin/env bash
set -euo pipefail

# Inference-only screen for retaining dense DRM evidence across outer
# denoising steps. Every arm uses the same checkpoint, AIRV views, batch, and
# evaluation seed; only the final-step log-probability consensus changes.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
CHECKPOINT="${DRM_EVIDENCE_CHECKPOINT:-$ROOT_DIR/results/clockfilm_memory_architecture_screen_20260728/mechanics/arc1easy24_b88_seed0_memory_v1/dense/step_1000}"
DATA_PATH="${DRM_EVIDENCE_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_EVIDENCE_OUTPUT_ROOT:-$ROOT_DIR/results/dense_evidence_screen_20260728}"
CONFIG_NAME="${DRM_EVIDENCE_CONFIG_NAME:-cfg_local_arc1_easy_support_eval_w512_c2}"
EVAL_BATCH="${DRM_EVIDENCE_EVAL_BATCH:-256}"
STEP="${DRM_EVIDENCE_STEP:-1000}"
EVAL_SEED="${DRM_EVIDENCE_EVAL_SEED:-1000}"
FEEDBACK="${DRM_EVIDENCE_FEEDBACK:-false}"
SPECS="${DRM_EVIDENCE_SPECS:-l4_d100_w025:4:1.0:0.25 l4_d100_w050:4:1.0:0.5 l4_d100_w100:4:1.0:1.0 l8_d100_w050:8:1.0:0.5 l8_d100_w100:8:1.0:1.0 l16_d100_w050:16:1.0:0.5 l8_d075_w100:8:0.75:1.0}"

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
if [[ "$FEEDBACK" != "true" && "$FEEDBACK" != "false" ]]; then
  echo "DRM_EVIDENCE_FEEDBACK must be true or false" >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT"
for spec in $SPECS; do
  IFS=: read -r name last_steps decay weight <<<"$spec"
  output_dir="$OUTPUT_ROOT/$name"
  metrics="$output_dir/step_$STEP/metrics.json"
  if [[ -s "$metrics" ]]; then
    echo "[evidence] reuse $name"
    continue
  fi
  if [[ -e "$output_dir" ]]; then
    echo "Refusing incomplete evidence namespace: $output_dir" >&2
    exit 1
  fi
  echo "[evidence] name=$name last=$last_steps decay=$decay weight=$weight feedback=$FEEDBACK"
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
    "+eval_drm_evidence_weight=$weight" \
    "+eval_drm_evidence_decay=$decay" \
    "+eval_drm_evidence_last_steps=$last_steps" \
    "+eval_drm_evidence_feedback=$FEEDBACK" \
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
    name, last_steps, decay, weight = spec.split(":")
    step_root = root / name / f"step_{step}"
    payload = json.loads((step_root / "metrics.json").read_text())
    metrics = payload["metrics"]
    predictions = torch.load(
        step_root / "predictions" / "all_preds.pt",
        map_location="cpu",
        weights_only=False,
    )
    labels = predictions["labels"]
    preds = predictions["preds"]
    valid = labels != -100
    # Distributed loaders pad the final global batch with identifier zero.
    # Those rows can still carry syntactically valid labels, so the reserved
    # blank puzzle identifier—not label content—is the reliable view filter.
    valid_views = predictions["puzzle_identifiers"] != 0
    per_view_accuracy = (
        ((preds == labels) & valid).sum(dim=1).to(torch.float32)
        / valid.sum(dim=1).clamp_min(1)
    )
    rows.append(
        {
            "arm": name,
            "last_steps": int(last_steps),
            "decay": float(decay),
            "weight": float(weight),
            "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
            "mean_cell_accuracy": (
                per_view_accuracy[valid_views].mean().item()
            ),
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
