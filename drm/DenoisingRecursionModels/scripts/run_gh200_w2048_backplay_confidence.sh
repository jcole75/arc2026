#!/usr/bin/env bash
set -euo pipefail

# Conditional, head-only BackPlay comparison.  This launcher is intentionally
# staged rather than queued: the serialized RemeDi precursor must finish first,
# and the GH200 already has a single-owner experiment chain.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_backplay_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
REMEDI_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_confidence_20260810"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_backplay_confidence_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
HEAD_STEPS="${DRM_BACKPLAY_HEAD_STEPS:-500}"
PROMPT_BATCH="${DRM_BACKPLAY_PROMPT_BATCH:-16}"
HEAD_LR="${DRM_BACKPLAY_HEAD_LR:-3e-4}"
SEED="${DRM_BACKPLAY_SEED:-826101}"
DELTA="${DRM_BACKPLAY_DELTA:-0.03125}"

test "$HEAD_STEPS" -eq 500 || {
  echo "matched BackPlay comparison requires 500 head steps" >&2
  exit 1
}
mkdir -p "$RUN_ROOT/train" "$RUN_ROOT/wandb"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$REMEDI_RUN/train/REMEDI_CONFIDENCE_TRAINING_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched RemeDi head training"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$REMEDI_RUN/train/summary.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_remedi_confidence.py \
    -k 'backplay or remedi'
  "$PY" -m py_compile models/drm_rl.py \
    scripts/train_drm_remedi_confidence.py
  bash -n scripts/run_gh200_w2048_backplay_confidence.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
paper=https://arxiv.org/abs/2601.06428v3
protocol=frozen DRM plus BackPlay look-back correctness-head SFT
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
matched_remedi_run=$REMEDI_RUN
training_split=support-derived train only; dynamic online complete augmentations
query_labels_loaded_for_head_training=false
artifact_source=lookback
lookback_step_size=$DELTA
artifact_budget=ceil(valid_output_cells*lookback_step_size)
drm_parameter_updates=0
head_steps=$HEAD_STEPS
head_prompt_batch=$PROMPT_BATCH
head_learning_rate=$HEAD_LR
head_optimizer=AdamW
promotion=held-out calibration must pass label-free baselines and beat matched RemeDi
EOF

if ! test -f "$RUN_ROOT/train/REMEDI_CONFIDENCE_TRAINING_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u scripts/train_drm_remedi_confidence.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --expected-checkpoint-sha256 "$SOURCE_SHA" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_ROOT/train" --steps "$HEAD_STEPS" \
      --prompt-batch-size "$PROMPT_BATCH" --artifact-source lookback \
      --lookback-step-size "$DELTA" --learning-rate "$HEAD_LR" \
      --holdout-fraction 0.20 --calibration-prompts 64 \
      --checkpoint-interval 100 --seed "$SEED" \
      --wandb-project ARC-2026-DRM-RL \
      --run-name drm_w2048_backplay_lookback_confidence_500 \
      --wandb-mode online
fi

"$PY" - "$RUN_ROOT/train/summary.json" "$REMEDI_RUN/train/summary.json" \
  "$RUN_ROOT/comparison.json" <<'PY_COMPARE'
import json
import sys
from pathlib import Path

backplay_path, remedi_path, out = map(Path, sys.argv[1:])
backplay = json.loads(backplay_path.read_text())
remedi = json.loads(remedi_path.read_text())

def extract(summary):
    winner = summary["winner"]
    row = winner["report"]["visible_correctness"]["remedi"]
    return {
        "step": int(winner["step"]),
        "checkpoint": winner["checkpoint"],
        "quality_gate_passed": bool(winner["quality_gate"]["passed"]),
        "auc": row["auc"],
        "brier": row["brier"],
        "error_recall_at_one": row["error_recall_at_one"],
        "error_precision_at_one": row["error_precision_at_one"],
        "positive_cells": int(row["positive_cells"]),
        "negative_cells": int(row["negative_cells"]),
    }

b = extract(backplay)
r = extract(remedi)
finite = all(
    value is not None
    for value in (
        b["auc"], b["brier"], b["error_recall_at_one"],
        r["auc"], r["brier"], r["error_recall_at_one"],
    )
)
beats_remedi = bool(
    finite
    and float(b["auc"]) > float(r["auc"])
    and float(b["brier"]) < float(r["brier"])
    and float(b["error_recall_at_one"]) >= float(r["error_recall_at_one"])
)
promote = bool(b["quality_gate_passed"] and beats_remedi)
payload = {
    "comparison": "matched frozen-DRM BackPlay versus synthetic RemeDi head",
    "selection_uses_query_labels": False,
    "backplay": b,
    "remedi": r,
    "beats_remedi": beats_remedi,
    "promotion_gate": (
        "BackPlay must pass every label-free baseline gate, then strictly "
        "improve held-out AUC and Brier over RemeDi without lower error recall"
    ),
    "promote_to_compute_matched_airv": promote,
}
temporary = out.with_suffix(out.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(out)
print(json.dumps(payload, indent=2, sort_keys=True))
PY_COMPARE

if "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["promote_to_compute_matched_airv"]' \
  "$RUN_ROOT/comparison.json"; then
  touch "$RUN_ROOT/BACKPLAY_CONFIDENCE_PROMOTED"
else
  touch "$RUN_ROOT/BACKPLAY_CONFIDENCE_REJECTED"
fi
touch "$RUN_ROOT/BACKPLAY_CONFIDENCE_COMPLETE"
echo "[$(date -Is)] BackPlay correctness-head comparison complete"
