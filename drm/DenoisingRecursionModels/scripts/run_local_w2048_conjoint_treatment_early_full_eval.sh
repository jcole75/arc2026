#!/usr/bin/env bash
set -euo pipefail

# Evaluate the source and completed 50k conjoint treatment without delaying the
# GH200's matched-control continuation.  The source baseline runs immediately;
# the treatment path waits for its arm-specific remote completion marker,
# transfers and validates the immutable endpoint, then runs the same pre-TTT
# AIRV-32 full suite on an otherwise-idle local GPU.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
REMOTE_HOST="${DRM_REMOTE_HOST:-ubuntu@192.222.50.245}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
REMOTE_RUN="$REMOTE_BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
REMOTE_CKPT_ROOT="$REMOTE_BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite"
REMOTE_FULL_EVAL="$REMOTE_BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"

EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
DATA_ROOT="${DRM_DATA_ROOT:-$EXTERNAL/arc2026-data/conjoint_full_eval_20260808}"
EVAL_DATA="$DATA_ROOT/arc15_hard100_arc2_full120_aug32_seed20260808"
MODEL_ROOT="${DRM_MODEL_ROOT:-$EXTERNAL/arc2026-models/drm/w2048_conjoint50k/input_denoising_lite}"
LOCAL_CHECKPOINT="$MODEL_ROOT/step_1650000"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
SOURCE_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
RUN_ROOT="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809}"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
TREATMENT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
EVAL_BATCH="${DRM_EVAL_BATCH:-128}"
EVAL_SEED=20260808

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
mkdir -p "$MODEL_ROOT" "$RUN_ROOT/provenance" \
  "$RUN_ROOT/evals/zero_shot/source/airv32" \
  "$RUN_ROOT/evals/zero_shot/input_denoising_lite/airv32"

exec 9>"$RUN_ROOT/watcher.lock"
flock -n 9 || { echo "another early-evaluation watcher already owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export WANDB_DIR="$RUN_ROOT/wandb"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
  "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR" "$TMPDIR" \
  "$TORCHINDUCTOR_CACHE_DIR"

wait_for_local_cuda() {
  # Do not collide with a user-started local CUDA workload while the watcher is
  # evaluating or waiting on the remote endpoint.
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -Eq '^[[:space:]]*[0-9]+'; do
    echo "[$(date -Is)] local CUDA compute process present; waiting"
    sleep 30
  done
}

# The remote suite audit already exists before either checkpoint is evaluated.
# Copy it now so the source baseline is subject to the same provenance gate.
rsync -a --partial --append-verify \
  "$REMOTE_HOST:$REMOTE_FULL_EVAL/suite_audit.json" \
  "$RUN_ROOT/provenance/remote_suite_audit.json"

for path in "$EVAL_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/train/all__inputs.npy" "$EVAL_DATA/train/all__labels.npy" \
  "$EVAL_DATA/test/all__inputs.npy" "$EVAL_DATA/test/all__labels.npy" \
  "$EVAL_DATA/test_puzzles.json" "$SOURCE_CHECKPOINT"; do
  test -s "$path" || { echo "missing required local artifact: $path" >&2; exit 1; }
done

echo "$SOURCE_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -
"$PY" scripts/audit_pretrain_checkpoint.py "$SOURCE_CHECKPOINT" \
  --expected-step 1600000 --expected-total-steps 1600000 \
  --forbidden-model-key-fragment input_denoiser \
  --output "$RUN_ROOT/provenance/source_checkpoint_audit.json"

"$PY" - "$EVAL_DATA" "$RUN_ROOT/provenance/remote_suite_audit.json" <<'PY_SUITE'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

data_root, audit_path = map(Path, sys.argv[1:])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

manifest_path = data_root / "eval_suite_manifest.json"
manifest = json.loads(manifest_path.read_text())
audit = json.loads(audit_path.read_text())
assert manifest["num_aug"] == 32
assert manifest["task_groups"] == {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
assert audit["status"] == "pass"
assert audit["query_labels_used_for_ttt"] is False
assert audit["manifests"]["airv32"]["sha256"] == sha256(manifest_path)
assert np.load(data_root / "train/all__inputs.npy", mmap_mode="r").shape == (25_014, 900)
assert np.load(data_root / "train/all__labels.npy", mmap_mode="r").shape == (25_014, 900)
assert np.load(data_root / "test/all__inputs.npy", mmap_mode="r").shape == (8_976, 900)
assert np.load(data_root / "test/all__labels.npy", mmap_mode="r").shape == (8_976, 900)
assert np.load(data_root / "train/all__puzzle_identifiers.npy").shape == (7_260,)
assert np.load(data_root / "test/all__puzzle_identifiers.npy").shape == (7_260,)
print("validated exact full-suite AIRV-32 layout and remote manifest identity")
PY_SUITE

SOURCE_OUT="$RUN_ROOT/evals/zero_shot/source/airv32"
SOURCE_METRICS="$SOURCE_OUT/step_1600000/metrics.json"
wait_for_local_cuda
if test ! -s "$SOURCE_METRICS"; then
  echo "[$(date -Is)] starting source pre-TTT AIRV-32 full evaluation"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$BASE_CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$SOURCE_OUT" --step 1600000 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi

SOURCE_EVALUATOR_DIR="$SOURCE_OUT/step_1600000/evaluators/ARC"
SOURCE_SHAPE_REPORT="$RUN_ROOT/source_shape_diagnostic.json"
if test ! -s "$SOURCE_SHAPE_REPORT"; then
  "$PY" scripts/analyze_arc_submission.py \
    --submission "$SOURCE_EVALUATOR_DIR/submission.json" \
    --solutions "$EVAL_DATA/test_puzzles.json" \
    --output "$SOURCE_SHAPE_REPORT"
fi

"$PY" - "$SOURCE_METRICS" "$SOURCE_CHECKPOINT" "$RUN_ROOT/source_result.json" <<'PY_SOURCE_RESULT'
import json
import sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row

metrics, checkpoint, output = map(Path, sys.argv[1:])
row = _row(metrics)
assert row["stage"] == "zero_shot" and row["arm"] == "source"
assert row["airv_views"] == 32 and row["step"] == 1_600_000
assert row["checkpoint"] == str(checkpoint)
assert row["coverage"] == {
    "arc15_hard100": {"tasks": 100, "queries": 100},
    "arc2_full120": {"tasks": 120, "queries": 172},
}
row.pop("_task_pass_scores", None)
output.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
print(json.dumps(row, indent=2, sort_keys=True))
PY_SOURCE_RESULT
touch "$RUN_ROOT/LOCAL_SOURCE_EVAL_COMPLETE"

REMOTE_COMPLETE="$REMOTE_RUN/input_denoising_lite/PRETRAIN_COMPLETE"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" \
  test -f "$REMOTE_COMPLETE"; do
  echo "[$(date -Is)] waiting for remote conjoint treatment step 1,650,000"
  sleep 30
done

echo "[$(date -Is)] treatment complete; transferring immutable endpoint"
rsync -a --partial --append-verify --info=progress2 \
  "$REMOTE_HOST:$REMOTE_CKPT_ROOT/step_1650000" "$LOCAL_CHECKPOINT"
rsync -a --partial --append-verify \
  "$REMOTE_HOST:$REMOTE_CKPT_ROOT/all_config.yaml" "$MODEL_ROOT/all_config.yaml"
rsync -a --partial --append-verify \
  "$REMOTE_HOST:$REMOTE_RUN/input_denoising_lite/run_manifest.json" \
  "$RUN_ROOT/provenance/pretrain_run_manifest.json"
for path in "$EVAL_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/test/all__inputs.npy" "$EVAL_DATA/test/all__labels.npy" \
  "$EVAL_DATA/test_puzzles.json" "$LOCAL_CHECKPOINT"; do
  test -s "$path" || { echo "missing required local artifact: $path" >&2; exit 1; }
done

"$PY" scripts/audit_pretrain_checkpoint.py "$LOCAL_CHECKPOINT" \
  --expected-step 1650000 --expected-total-steps 1650000 \
  --required-model-key-fragment input_denoiser \
  --expected-required-key-count 28 --require-optimizer-state \
  --output "$RUN_ROOT/provenance/checkpoint_audit.json"

"$PY" - "$LOCAL_CHECKPOINT" "$EVAL_DATA" "$RUN_ROOT/provenance" <<'PY_PROVENANCE'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

checkpoint, data_root, provenance = map(Path, sys.argv[1:])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

manifest = json.loads((provenance / "pretrain_run_manifest.json").read_text())
suite_audit = json.loads((provenance / "remote_suite_audit.json").read_text())
suite_manifest_path = data_root / "eval_suite_manifest.json"
suite_manifest = json.loads(suite_manifest_path.read_text())

assert manifest["arm"] == "input_denoising_lite"
assert manifest["start_step"] == 1_600_000
assert manifest["stop_step"] == 1_650_000
assert manifest["resume_step"] == 1_600_000
assert manifest["data_sampling_weight_unit"] == "example"
assert manifest["realized_examples_per_batch"] == [51, 10, 3]
assert manifest["dynamic_online_augmentation"] == {
    "enabled": True, "dihedral": True, "color": True, "translation": True
}
assert manifest["final_checkpoint_sha256"] == sha256(checkpoint)
assert suite_manifest["num_aug"] == 32
assert suite_manifest["task_groups"] == {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
assert suite_audit["status"] == "pass"
assert suite_audit["query_labels_used_for_ttt"] is False
assert suite_audit["manifests"]["airv32"]["sha256"] == sha256(suite_manifest_path)
# build_arc_eval_suite stores the canonical view in addition to the requested
# 32 augmentations.  Guard the exact realized layout rather than incorrectly
# treating num_aug as the total row multiplier.
assert np.load(data_root / "train/all__inputs.npy", mmap_mode="r").shape == (25_014, 900)
assert np.load(data_root / "train/all__labels.npy", mmap_mode="r").shape == (25_014, 900)
assert np.load(data_root / "test/all__inputs.npy", mmap_mode="r").shape == (8_976, 900)
assert np.load(data_root / "test/all__labels.npy", mmap_mode="r").shape == (8_976, 900)
assert np.load(data_root / "train/all__puzzle_identifiers.npy").shape == (7_260,)
assert np.load(data_root / "test/all__puzzle_identifiers.npy").shape == (7_260,)

record = {
    "status": "pass",
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": sha256(checkpoint),
    "checkpoint_step": 1_650_000,
    "pretraining_examples": 50_000 * 64,
    "suite": "ARC-1.5 hard100 plus full ARC-AGI-2 evaluation",
    "task_counts": {"arc15_hard100": 100, "arc2_full120": 120},
    "query_counts": {"arc15_hard100": 100, "arc2_full120": 172},
    "airv_views": 32,
    "ttt_steps": 0,
    "input_denoising_at_inference": False,
}
(provenance / "early_eval_provenance.json").write_text(
    json.dumps(record, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(record, indent=2, sort_keys=True))
PY_PROVENANCE

wait_for_local_cuda

OUT="$RUN_ROOT/evals/zero_shot/input_denoising_lite/airv32"
METRICS="$OUT/step_1650000/metrics.json"
if test ! -s "$METRICS"; then
  echo "[$(date -Is)] starting clean-input pre-TTT AIRV-32 full evaluation"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$TREATMENT_CONFIG" \
      --checkpoint "$LOCAL_CHECKPOINT" --output-dir "$OUT" --step 1650000 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi

TREATMENT_EVALUATOR_DIR="$OUT/step_1650000/evaluators/ARC"
TREATMENT_SHAPE_REPORT="$RUN_ROOT/treatment_shape_diagnostic.json"
if test ! -s "$TREATMENT_SHAPE_REPORT"; then
  "$PY" scripts/analyze_arc_submission.py \
    --submission "$TREATMENT_EVALUATOR_DIR/submission.json" \
    --solutions "$EVAL_DATA/test_puzzles.json" \
    --output "$TREATMENT_SHAPE_REPORT"
fi

"$PY" - "$METRICS" "$LOCAL_CHECKPOINT" "$RUN_ROOT/early_result.json" <<'PY_RESULT'
import json
import sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row

metrics, checkpoint, output = map(Path, sys.argv[1:])
row = _row(metrics)
assert row["stage"] == "zero_shot"
assert row["arm"] == "input_denoising_lite"
assert row["airv_views"] == 32
assert row["step"] == 1_650_000
assert row["checkpoint"] == str(checkpoint)
assert row["coverage"] == {
    "arc15_hard100": {"tasks": 100, "queries": 100},
    "arc2_full120": {"tasks": 120, "queries": 172},
}
row.pop("_task_pass_scores", None)
output.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
print(json.dumps(row, indent=2, sort_keys=True))
PY_RESULT

"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$SOURCE_EVALUATOR_DIR/candidate_diagnostics.json" \
  --treatment "$TREATMENT_EVALUATOR_DIR/candidate_diagnostics.json" \
  --output "$RUN_ROOT/source_vs_treatment_candidate_ranks.json"

touch "$RUN_ROOT/LOCAL_EARLY_EVAL_COMPLETE"
echo "[$(date -Is)] early full conjoint treatment evaluation complete"
