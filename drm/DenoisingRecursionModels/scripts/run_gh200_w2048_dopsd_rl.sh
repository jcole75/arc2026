#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_dopsd_20260809}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
DPS_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809"
GDSD_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809"
FINAL_QUEUE_RUN="${DRM_FINAL_QUEUE_RUN:-$BASE/runs/drm_w2048_step1600k_sdrl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_dopsd_rl_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(25 50 75 100 125 150 175 200)
EVAL_BATCH=192
EVAL_SEED=20260808

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# This experiment is evidence-gated rather than merely serialized. dOPSD is
# another dense trajectory signal, so it is justified only when at least one
# of the already-prespecified dense-credit arms improves the common control.
while ! test -f "$DPS_RUN/DENOISING_PROGRESS_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for denoising-progress dense-credit result"
  sleep 30
done
while ! test -f "$GDSD_RUN/GDSD_TLC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for GDSD-TLC dense-credit result"
  sleep 30
done
# GDSD also releases the main post-conjoint queue. Waiting for its result alone
# would let dOPSD and EGSPO wake simultaneously and contend for the sole GH200.
# Preserve the evidence gate above, but serialize this optional arm after the
# final SD-RL stage of the already-queued chain.
while ! test -f "$FINAL_QUEUE_RUN/SDRL_COMPLETE"; do
  echo "[$(date -Is)] waiting for final serialized SD-RL marker"
  sleep 60
done

if ! test -f "$RUN_ROOT/DOPSD_GATE_EVALUATED"; then
  "$PY" scripts/select_dopsd_gate.py \
    --prior-summary "$PRIOR_RUN/airv32_summary.json" \
    --denoising-progress-summary "$DPS_RUN/random_airv32_summary.json" \
    --gdsd-summary "$GDSD_RUN/random_airv32_summary.json" \
    --output "$RUN_ROOT/gate.json"
  touch "$RUN_ROOT/DOPSD_GATE_EVALUATED"
fi

if test "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["run_dopsd"]).lower())' "$RUN_ROOT/gate.json")" != true; then
  touch "$RUN_ROOT/DOPSD_RL_SKIPPED"
  echo "[$(date -Is)] dOPSD skipped because neither prior dense-credit arm beat control"
  exit 0
fi

if ! test -f "$RUN_ROOT/DOPSD_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_train_drm_rl_views.py -k dopsd
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  touch "$RUN_ROOT/DOPSD_PREFLIGHT_COMPLETE"
fi

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -f "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_VALIDATE'
import json, math, sys
x = json.load(open(sys.argv[1])); assert x["checkpoint"] == sys.argv[2]
assert int(x["step"]) == int(sys.argv[3]); m = x["metrics"]; views = int(sys.argv[4])
for k in (1, 2, 5, 10, views):
    assert math.isfinite(float(m[f"ARC/arc2_holdout30/pass@{k}"]))
assert math.isfinite(float(m["all"]["accuracy"]))
PY_VALIDATE
}

evaluate_one() {
  local remasking="$1" views="$2" checkpoint="$3" step="$4"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"; then
  if test ! -s "$RUN_ROOT/arm/step_200"; then
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_dopsd_verified_jsd05_g4_v2_b8_s200_seed820081 \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --token-objective dopsd --dopsd-coef 1.0 \
      --dopsd-mask-threshold 0.5 --dopsd-jsd-beta 0.5 \
      --optimizer adam_atan2 --learning-rate 1e-6 \
      --sft-coef 0.25 --position-coef 0.0 --entropy-coef 0.0 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 1 --checkpoint-interval 25 --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed 820081 --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  fi
  touch "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"
fi

for step in "${MILESTONES[@]}"; do
  evaluate_one random 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SELECT'
import json, sys
from pathlib import Path

root, prior = map(Path, sys.argv[1:]); rows = []
for p in sorted((root / "evals/random/airv32").glob("step_*/metrics.json")):
    x = json.loads(p.read_text()); m = x["metrics"]
    step = int(p.parent.name.split("_")[-1])
    rows.append({
        "arm": "dopsd_verified_jsd0.5", "rl_step": step,
        "checkpoint": x["checkpoint"],
        **{f"pass@{k}": m[f"ARC/arc2_holdout30/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": m["all"]["accuracy"],
        "shape_accuracy": m["all"].get("shape_accuracy"),
    })
winner = max(rows, key=lambda r: (
    r["pass@2"], r["pass@1"], r["pass@5"], r["pass@10"], r["cell_accuracy"]
))
summary = {
    "protocol": "verified trajectory-derived on-policy self-distillation over actual DRM remasking states",
    "teacher": "same-model detached average over all strictly later states where the cell remains masked",
    "endpoint_fallback": False,
    "selection": "random AIRV32; pass@2, pass@1, pass@5, pass@10, cell",
    "rows": rows,
    "winner": winner,
    "baselines": {
        "control": json.loads((prior / "airv32_summary.json").read_text())["control"],
        "generalized_reinforce": json.loads((prior / "winner.json").read_text()),
    },
}
(root / "random_airv32_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(root / "winner.json").write_text(json.dumps(winner, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY_SELECT

WINNER_STEP="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/arm/step_$WINNER_STEP"
evaluate_one confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$PRIOR_RUN/evals/confidence_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/confidence/airv$views/step_$WINNER_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/control_vs_winner_confidence_airv$views.json"
done

touch "$RUN_ROOT/DOPSD_RL_COMPLETE"
echo "[$(date -Is)] dOPSD RL screen complete winner_step=$WINNER_STEP"
