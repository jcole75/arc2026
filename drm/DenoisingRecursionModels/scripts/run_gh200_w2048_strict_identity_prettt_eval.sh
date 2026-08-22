#!/usr/bin/env bash
set -euo pipefail

# Strict pre-TTT identity-only control. Unlike the existing TTT=0 AIRV-32
# diagnostic, this dataset has num_aug=0 and therefore exactly one model sample
# per official query. It runs after the conjoint full evaluation and before the
# RL-transfer factorial so it cannot perturb any prespecified conjoint result.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
PRETRAIN_CKPT="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
SOURCE="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000"
DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_strict_identity_prettt_full_eval_20260810}"
BASE_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"
EVAL_SEED=20260808

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another strict identity evaluator owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$CONJOINT_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for validated conjoint full evaluation"
  sleep 60
done
while ! test -f "$BATCH_RUN/INFERENCE_BATCH_SCREEN_COMPLETE"; do
  echo "[$(date -Is)] waiting for inference batch throughput screen"
  sleep 30
done

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$("$PY" - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}, batch
print(batch)
PY_BATCH
)"
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

DRM_RESOLVED_EVAL_BATCH="$EVAL_BATCH" "$PY" - "$DATA/eval_suite_manifest.json" "$RUN_ROOT/protocol.json" \
  "$SOURCE" "$PRETRAIN_CKPT/matched_control/step_1650000" \
  "$PRETRAIN_CKPT/input_denoising_lite/step_1650000" <<'PY_AUDIT'
import hashlib, json, os, sys
from pathlib import Path

manifest_path, output, *checkpoints = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
assert manifest["version"] == "drm-arc-checkpoint-eval-suite-v1"
assert manifest["num_aug"] == 0
assert manifest["seed"] == 20260808
assert manifest["task_groups"] == {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

record = {
    "protocol": "strict identity-only pre-TTT full-suite evaluation",
    "ttt_steps": 0,
    "airv_augmentations": 0,
    "samples_per_query": 1,
    "inference_batch": int(os.environ["DRM_RESOLVED_EVAL_BATCH"]),
    "tasks": 220,
    "queries": 272,
    "checkpoint_sha256": {path.as_posix(): sha256(path) for path in checkpoints},
    "interpretation": "ordinary identity-view decoding; no per-task adaptation and no augmented inference",
}
output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
PY_AUDIT

evaluate_one() {
  local arm="$1" checkpoint="$2" step="$3" config="$4"
  local out="$RUN_ROOT/evals/$arm"
  local metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
        "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
        +evaluators.0.save_view_diagnostics=true \
        "evaluators.0.pass_Ks=[1]"
  fi
  test -s "$metrics"
  test -s "$out/step_$step/evaluators/ARC/candidate_diagnostics.json"
  test -s "$out/step_$step/evaluators/ARC/view_diagnostics.json"
}

evaluate_one source "$SOURCE" 1600000 "$BASE_CONFIG"
evaluate_one matched_control "$PRETRAIN_CKPT/matched_control/step_1650000" 1650000 "$BASE_CONFIG"
evaluate_one input_denoising_lite "$PRETRAIN_CKPT/input_denoising_lite/step_1650000" 1650000 "$CONJOINT_CONFIG"

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import hashlib, json, math, os, sys
from pathlib import Path

root = Path(sys.argv[1])
arms = (("source", 1600000), ("matched_control", 1650000), ("input_denoising_lite", 1650000))
rows = []

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for arm, step in arms:
    stage = root / "evals" / arm / f"step_{step}"
    metrics_path = stage / "metrics.json"
    diagnostics_path = stage / "evaluators/ARC/candidate_diagnostics.json"
    views_path = stage / "evaluators/ARC/view_diagnostics.json"
    metrics = json.loads(metrics_path.read_text())["metrics"]
    diagnostics = json.loads(diagnostics_path.read_text())
    views = json.loads(views_path.read_text())
    queries = diagnostics["queries"]
    assert len(queries) == 272
    assert len({q["task_name"] for q in queries}) == 220
    assert all(q["candidate_count"] == 1 and len(q["ranked_candidates"]) == 1 for q in queries)
    assert all(q["ranked_candidates"][0]["vote_count"] == 1 for q in queries)
    assert views["contains_query_labels"] is False
    assert views["record_count"] == 272
    assert len(views["records"]) == 272
    for record in views["records"]:
        assert record["prediction_hash"]
        assert record["view_name"]
    prefix15 = "ARC/arc15_hard100/pass@1"
    prefix2 = "ARC/arc2_full120/pass@1"
    all_metrics = metrics["all"]
    row = {
        "arm": arm,
        "checkpoint_step": step,
        "arc15_pass@1": float(metrics[prefix15]),
        "arc2_pass@1": float(metrics[prefix2]),
        "cell_accuracy": float(all_metrics["accuracy"]),
        "exact_accuracy": float(all_metrics["exact_accuracy"]),
        "shape_accuracy": float(all_metrics["shape_accuracy"]),
        "metrics_sha256": sha256(metrics_path),
        "candidate_diagnostics_sha256": sha256(diagnostics_path),
        "view_diagnostics_sha256": sha256(views_path),
    }
    assert all(math.isfinite(value) for key, value in row.items() if isinstance(value, float))
    rows.append(row)

summary = {
    "schema_version": 1,
    "status": "complete",
    "strict_identity_only": True,
    "ttt_steps": 0,
    "airv_augmentations": 0,
    "tasks": 220,
    "queries": 272,
    "rows": rows,
}
temporary = root / "summary.json.tmp"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, root / "summary.json")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/STRICT_IDENTITY_PRETTT_EVAL_COMPLETE"
echo "[$(date -Is)] strict identity-only pre-TTT full evaluation complete"
