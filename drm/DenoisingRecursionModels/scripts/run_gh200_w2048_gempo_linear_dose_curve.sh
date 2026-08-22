#!/usr/bin/env bash
set -Eeuo pipefail

# Parameterized reduced-dev50 GeMPO-Linear 25/50/100-update dose curve.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="$BASE/runs/drm_w2048_gempo_reduced_dev50_20260812"
SHORT="$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812"
SEED="${DRM_RL_SEED:?set DRM_RL_SEED}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
SOURCE="$SHORT/checkpoints/step_400_raw"
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
MILESTONES=(25 50 100)

mkdir -p "$RUN" "$RUN/arm" "$RUN/evals" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

bash -n scripts/run_gh200_w2048_gempo_linear_dose_curve.sh
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_w2048_gempo_linear_dose_curve_launcher.py \
  tests/test_drm_rl.py tests/test_train_drm_rl.py -k 'gempo or gempo_linear_dose'
test -f "$PARENT/GEMPO_REDUCED_DEV50_TERMINAL"
"$PY" scripts/validate_short_horizon_ttt_source.py "$SHORT/source.json" \
  --minimum-examples 24000 --maximum-examples 27000
"$PY" - "$PARENT/cross_seed_summary.json" "$SEED" <<'PY_GUARD'
import json,sys
x=json.load(open(sys.argv[1])); seed=int(sys.argv[2])
assert x["status"]=="complete" and len(x["rows"])==3
assert x["objective"]=="GeMPO-Linear lambda=2, 50 updates"
assert seed in {820240,820241}
PY_GUARD

if ! test -s "$RUN/arm/step_100"; then
  test ! -e "$RUN/arm/rl_run.json" || { echo "refusing incomplete dose trajectory" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/arm" \
      --run-name "w2048_gempo_linear_dose_seed${SEED}" \
      --steps 100 --policy-epochs 1 --prompt-batch-size 16 --group-size 4 \
      --augmentation-views 1 --gradient-boundaries 1 \
      --gradient-boundary-selection random_uniform_all --wd1-mask-samples 1 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0 --position-coef 0 \
      --entropy-coef 0 --on-policy-elbo-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --checkpoint-interval 25 --checkpoint-keep 4 \
      --max-grad-norm 1 --seed "$SEED" --disable-compile \
      --token-objective gempo --gempo-temperature 2 --gempo-negative-floor 0 \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi
for step in "${MILESTONES[@]}"; do
  checkpoint="$RUN/arm/step_$step"; test -s "$checkpoint"
  out="$RUN/evals/step_$step"
  if ! test -s "$out/step_$step/metrics.json"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
      --step "$step" global_batch_size=192 "data_paths=[$EVAL8]" \
      "data_paths_test=[$EVAL8]" eval_seed=20260810 \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$SHORT/evals/raw/step_400/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$out/step_$step/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN/source_vs_step${step}_paired_rank.json"
done

"$PY" - "$SHORT/summary.json" "$RUN" "$SEED" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
source=json.load(open(sys.argv[1]))["winner"]; root=Path(sys.argv[2]); seed=int(sys.argv[3]); rows=[]
for step in (25,50,100):
    p=root/f"evals/step_{step}/step_{step}/metrics.json"; m=json.load(open(p))["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    ck=root/f"arm/step_{step}"
    rows.append({"step":step,"checkpoint":str(ck),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
      "covered":sum(r.get("correct_rank") is not None for r in q),
      "paired_rank":str(root/f"source_vs_step{step}_paired_rank.json")})
def key(r): return (r["combined"]["pass@2"],r["combined"]["pass@8"],r["combined"]["pass@1"],r["cell_accuracy"],-r["step"])
payload={"status":"complete","scope":"reduced dev50 AIRV-8 only","seed":seed,
 "objective":"continuous GeMPO-Linear lambda=2 dose curve",
 "source":{"combined":source["combined"],"covered":source["oracle_queries"]},
 "rows":rows,"winner":max(rows,key=key),"selection_uses_query_labels":True}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY
find "$RUN/arm" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"; touch "$RUN/GEMPO_LINEAR_DOSE_CURVE_COMPLETE"
echo "[$(date -Is)] GeMPO-Linear dose curve complete"
