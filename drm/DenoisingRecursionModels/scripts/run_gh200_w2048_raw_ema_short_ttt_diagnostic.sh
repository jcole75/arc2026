#!/usr/bin/env bash
set -Eeuo pipefail

# Compare the raw learner and EMA-0.999 weights at the terminal 800-update
# point of the reduced-dev50 1e-5 trajectory.  Extract before recovery cleanup,
# then evaluate only after the owning curve releases CUDA.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_short_ttt_curve_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CURVE="${DRM_CURVE_RUN:-$BASE/runs/drm_w2048_dev50_short_ttt_lr1e5_exposure_curve_20260811}"
SWEEP="${DRM_SWEEP_RUN:-$BASE/runs/drm_w2048_dev50_ttt_lr_sweep_20260811}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dev50_raw_vs_ema_lr1e5_20260811}"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
STATE="$CURVE/checkpoints/training_state_step_800.pt"
EMA="$CURVE/checkpoints/step_800"
RAW="$RUN/checkpoints/step_800_raw"
METRICS="$RUN/eval/step_800/metrics.json"

mkdir -p "$RUN/checkpoints" "$RUN/eval"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another raw-vs-EMA diagnostic owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -s "$STATE" || ! test -s "$EMA"; do
  echo "[$(date -Is)] waiting for matched raw/EMA step-800 artifacts"
  sleep 10
done

if ! test -s "$RAW"; then
  "$PY" scripts/extract_raw_ttt_checkpoint.py \
    --training-state "$STATE" --ema-checkpoint "$EMA" --output "$RAW"
fi
"$PY" - "$STATE" "$EMA" "$RAW" "$RUN/extraction.json" <<'PY_EXTRACT'
import hashlib, json, sys, torch
from pathlib import Path
state_path,ema_path,raw_path,out=map(Path,sys.argv[1:])
state=torch.load(state_path,map_location="cpu",weights_only=False)
ema=torch.load(ema_path,map_location="cpu",weights_only=False)
raw=torch.load(raw_path,map_location="cpu",weights_only=False)
assert state["step"]==ema["step"]==raw["step"]==800
assert state["source_checkpoint"]==ema["source_checkpoint"]==raw["source_checkpoint"]
assert raw["ema"] is False and raw["diagnostic_variant"]=="raw_ttt_learner"
assert set(state["model_state_dict"])==set(ema["model_state_dict"])==set(raw["model_state_dict"])
assert all(torch.equal(state["model_state_dict"][k],raw["model_state_dict"][k]) for k in state["model_state_dict"])
payload={"status":"pass","step":800,"raw_checkpoint":str(raw_path),
         "raw_checkpoint_sha256":hashlib.sha256(raw_path.read_bytes()).hexdigest(),
         "ema_checkpoint":str(ema_path),
         "ema_checkpoint_sha256":hashlib.sha256(ema_path.read_bytes()).hexdigest()}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_EXTRACT

while ! test -f "$CURVE/TTT_EXPOSURE_CURVE_TERMINAL"; do
  echo "[$(date -Is)] raw extracted; waiting for owning curve terminal"
  sleep 15
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$RAW" --output-dir "$RUN/eval" \
    --step 800 global_batch_size=192 "data_paths=[$EVAL8]" \
    "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,8]" +evaluators.0.save_view_diagnostics=true
fi

while ! test -f "$SWEEP/TTT_LR_SWEEP_SUMMARY_COMPLETE"; do
  echo "[$(date -Is)] raw eval complete; waiting for cross-LR summary"
  sleep 10
done

"$PY" - "$METRICS" "$CURVE/summary.json" "$SWEEP/summary.json" \
  "$RUN/extraction.json" "$RUN/summary.json" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
metrics_path,curve_path,sweep_path,extraction_path,out=map(Path,sys.argv[1:])
m=json.loads(metrics_path.read_text())["metrics"]
curve=json.loads(curve_path.read_text())
sweep=json.loads(sweep_path.read_text())
extract=json.loads(extraction_path.read_text())
queries=json.loads((metrics_path.parent/"evaluators/ARC/candidate_diagnostics.json").read_text())["queries"]
raw={"tag":"raw_lr1e5_step800","kind":"raw_ttt_learner_diagnostic",
     "checkpoint":extract["raw_checkpoint"],
     "checkpoint_sha256":extract["raw_checkpoint_sha256"],
     "optimizer_steps":800,"effective_ttt_examples":50136,
     "mean_augmented_presentations_per_support_row":50136/174,
     "ema_cumulative_update_weight":None,
     "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
     "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
     "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
     "cell_accuracy":float(m["all"]["accuracy"]),
     "shape_accuracy":float(m["all"]["shape_accuracy"]),
     "oracle_queries":sum(q.get("correct_rank") is not None for q in queries)}
ema=next(r for r in curve["rows"] if r["tag"]=="short_step800")
cross=sweep["best_short_available"]
def key(r):
    return (r["arc2_holdout30"]["pass@2"],r["arc2_holdout30"]["pass@8"],
            r["combined"]["pass@2"],r["cell_accuracy"],
            -r["effective_ttt_examples"])
payload={"status":"complete","evaluation_scope":"reduced dev50 only: ARC-1.5 hard20 plus ARC-2 holdout30",
         "airv":8,"selection_uses_query_labels":True,
         "purpose":"diagnose EMA-0.999 lag at 800 TTT updates",
         "raw":raw,"matched_ema":ema,"cross_lr_best_ema":cross,
         "raw_minus_matched_ema_cell_accuracy":raw["cell_accuracy"]-ema["cell_accuracy"],
         "raw_outperforms_cross_lr_best":key(raw)>key(cross),
         "selection_key":"ARC2 pass@2, ARC2 pass@8, combined pass@2, cell accuracy, lower exposure"}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

if "$PY" -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["raw_outperforms_cross_lr_best"])' "$RUN/summary.json"; then
  touch "$RUN/RAW_OUTPERFORMS_CROSS_LR"
else
  rm -f "$RAW"
  touch "$RUN/NONWINNING_RAW_CHECKPOINT_CLEANED"
fi
rm -f "$RUN/BLOCKED"
touch "$RUN/RAW_EMA_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] raw-vs-EMA diagnostic terminal"
