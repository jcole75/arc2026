#!/usr/bin/env bash
set -euo pipefail

# RemeDi's dense confidence SFT is a causal precursor to trajectory-level
# remasking RL, not another solver-RL arm.  Train only the confidence head on
# support labels, screen held-out calibration, then compare its label-free
# NAVIRA remasking behavior at matched forward-call budgets.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_remedi_confidence_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="$BASE/runs/drm_w2048_step1600k_ttt5k_dtreerpo_distill_20260810"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_confidence_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
HEAD_STEPS="${DRM_REMEDI_HEAD_STEPS:-500}"
PROMPT_BATCH="${DRM_REMEDI_PROMPT_BATCH:-16}"
HEAD_LR="${DRM_REMEDI_HEAD_LR:-3e-4}"
SEED="${DRM_REMEDI_SEED:-826101}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

test "$HEAD_STEPS" -eq 500 || {
  echo "prespecified RemeDi confidence screen requires 500 steps" >&2
  exit 1
}
mkdir -p "$RUN_ROOT/train" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$PREDECESSOR/DTREERPO_DISTILL_COMPLETE" \
  && ! test -f "$PREDECESSOR/DTREERPO_DISTILL_SKIPPED"; do
  echo "[$(date -Is)] waiting for serialized d-TreeRPO predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug8/eval_suite_manifest.json" \
  "$SUITES/aug32/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_remedi_confidence.py \
    -k remedi
  "$PY" -m py_compile models/drm_rl.py \
    scripts/train_drm_remedi_confidence.py evaluate_checkpoint.py
  bash -n scripts/run_gh200_w2048_remedi_confidence.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
official_paper=https://arxiv.org/abs/2509.23653
official_code=https://github.com/maple-research-lab/RemeDi
official_code_commit=2e1b19d34db09e345898f6c5b6ed60418659821a
protocol=frozen DRM plus dense RemeDi confidence-head SFT before trajectory RL
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only; dynamic online complete augmentations
query_labels_loaded_for_head_training=false
rho_mask=t
rho_incorrect=4*0.1*t*(1-t) among visible cells
head_target=clean visible 1; incorrect visible 0; masked stopgrad P_DRM(gold|state)
drm_parameter_updates=0
head_steps=$HEAD_STEPS
head_prompt_batch=$PROMPT_BATCH
head_learning_rate=$HEAD_LR
head_optimizer=AdamW
head_milestones=100 200 300 400 500
screen=AIRV8 matched 17 forward calls
confirmation=AIRV32 only after held-out support gate and AIRV8 improvement
trajectory_rl=deferred until confidence SFT passes both causal gates
EOF

if ! test -f "$RUN_ROOT/train/REMEDI_CONFIDENCE_TRAINING_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u scripts/train_drm_remedi_confidence.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --expected-checkpoint-sha256 "$SOURCE_SHA" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_ROOT/train" --steps "$HEAD_STEPS" \
      --prompt-batch-size "$PROMPT_BATCH" --replacement-scale 0.1 \
      --learning-rate "$HEAD_LR" --holdout-fraction 0.20 \
      --calibration-prompts 64 --checkpoint-interval 100 --seed "$SEED" \
      --wandb-project ARC-2026-DRM-RL \
      --run-name drm_w2048_remedi_dense_confidence_500 \
      --wandb-mode online
fi

if ! test -f "$RUN_ROOT/train/REMEDI_CONFIDENCE_GATE_PASSED"; then
  echo "[$(date -Is)] RemeDi confidence failed held-out support calibration"
  touch "$RUN_ROOT/REMEDI_DECODING_SKIPPED" "$RUN_ROOT/REMEDI_CONFIDENCE_COMPLETE"
  exit 0
fi

read -r QUALITY_STEP QUALITY_CHECKPOINT <<<"$("$PY" - "$RUN_ROOT/train/summary.json" <<'PY_WINNER'
import json,sys
w=json.load(open(sys.argv[1]))['winner']
print(w['step'],w['checkpoint'])
PY_WINNER
)"
test -s "$QUALITY_CHECKPOINT"

metrics_valid() {
  local path="$1" arm="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_CHECKPOINT" "$arm" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
arm=sys.argv[3]; views=int(sys.argv[4]); g='ARC/arc2_holdout30'
for k in (1,2,5,views): assert math.isfinite(float(x['metrics'][f'{g}/pass@{k}']))
assert math.isfinite(float(x['metrics']['all']['accuracy']))
q=x['benchmark']['prism_quality_head']
assert bool(q['enabled'])==arm.startswith('remedi')
PY_METRICS
}

evaluate_one() {
  local views="$1" arm="$2" steps="$3" passes="$4" mode="$5"
  local temperature="${6:-0.1}" quality_checkpoint="${7:-}"
  local out="$RUN_ROOT/evals/airv$views/$arm/quality_step_$QUALITY_STEP"
  local metrics="$out/step_5000/metrics.json"
  if metrics_valid "$metrics" "$arm" "$views"; then return; fi
  mkdir -p "$out"
  local score_pass=false
  test "$passes" -eq 1 && score_pass=true
  local quality_args=()
  if test -n "$quality_checkpoint"; then
    quality_args=(--prism-quality-head-checkpoint "$quality_checkpoint")
  fi
  local pass_ks="[1,2,5,$views]"
  test "$views" -ge 10 && pass_ks="[1,2,5,10,$views]"
  echo "[$(date -Is)] RemeDi arm=$arm AIRV-$views calls=$((steps * (1 + passes) + passes))"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" "${quality_args[@]}" \
      --output-dir "$out" --step 5000 global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" "data_paths_test=[$SUITES/aug$views]" \
      eval_seed="$EVAL_SEED" arch.diffusion_num_inference_steps="$steps" \
      +eval_drm_refinement_passes="$passes" \
      +eval_drm_refinement_initial_mask_fraction=0.25 \
      +eval_drm_refinement_mask_mode="$mode" \
      +eval_drm_refinement_score_pass="$score_pass" \
      +eval_drm_refinement_sampling_temperature="$temperature" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  metrics_valid "$metrics" "$arm" "$views"
}

# Seventeen matched forward calls: one-pass ordinary decoding or an 8-step
# draft, one score pass, and an 8-step refinement.
evaluate_one 8 ordinary17 17 0 random
evaluate_one 8 random25 8 1 random
evaluate_one 8 confidence25 8 1 confidence
evaluate_one 8 stochastic_confidence25_tau005 8 1 stochastic_confidence 0.05
evaluate_one 8 stochastic_confidence25_tau020 8 1 stochastic_confidence 0.20
evaluate_one 8 remedi_quality25 8 1 prism_quality 0.1 "$QUALITY_CHECKPOINT"
evaluate_one 8 remedi_stochastic25_tau005 8 1 stochastic_prism_quality 0.05 "$QUALITY_CHECKPOINT"
evaluate_one 8 remedi_stochastic25_tau020 8 1 stochastic_prism_quality 0.20 "$QUALITY_CHECKPOINT"

"$PY" - "$RUN_ROOT" "$QUALITY_STEP" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); quality_step=int(sys.argv[2]); g='ARC/arc2_holdout30'
rows=[]
for p in sorted((root/'evals/airv8').glob(f'*/quality_step_{quality_step}/step_5000/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; arm=p.parents[2].name
    rows.append({'arm':arm,**{f'pass@{k}':float(m[f'{g}/pass@{k}']) for k in (1,2,5,8)},
                 'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)})
def key(r): return tuple(r[f'pass@{k}'] for k in (2,1,5,8))+(r['cell_accuracy'],)
treatments=[r for r in rows if r['arm'].startswith('remedi')]
controls=[r for r in rows if not r['arm'].startswith('remedi')]
treatment=max(treatments,key=key); control=max(controls,key=key)
out={'selection':'pass@2,p1,p5,p8,cell','quality_step':quality_step,'rows':rows,
     'best_remedi':treatment,'best_compute_matched_control':control,
     'promote':key(treatment)>key(control)}
(root/'airv8_summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2,sort_keys=True))
PY_SELECT

if ! "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["promote"]' \
  "$RUN_ROOT/airv8_summary.json"; then
  touch "$RUN_ROOT/REMEDI_DECODING_REJECTED" "$RUN_ROOT/REMEDI_CONFIDENCE_COMPLETE"
  echo "[$(date -Is)] RemeDi confidence did not beat compute-matched controls"
  exit 0
fi

WINNER_ARM="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_remedi"]["arm"])' "$RUN_ROOT/airv8_summary.json")"
case "$WINNER_ARM" in
  remedi_quality25) MODE=prism_quality; TEMP=0.1 ;;
  *tau005) MODE=stochastic_prism_quality; TEMP=0.05 ;;
  *tau020) MODE=stochastic_prism_quality; TEMP=0.20 ;;
  *) echo "unknown RemeDi winner: $WINNER_ARM" >&2; exit 1 ;;
esac
evaluate_one 32 ordinary17 17 0 random
evaluate_one 32 random25 8 1 random
evaluate_one 32 confidence25 8 1 confidence
evaluate_one 32 stochastic_confidence25_tau005 8 1 stochastic_confidence 0.05
evaluate_one 32 stochastic_confidence25_tau020 8 1 stochastic_confidence 0.20
evaluate_one 32 "$WINNER_ARM" 8 1 "$MODE" "$TEMP" "$QUALITY_CHECKPOINT"

"$PY" - "$RUN_ROOT" "$QUALITY_STEP" "$WINNER_ARM" <<'PY_FINAL'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); quality_step=int(sys.argv[2]); winner=sys.argv[3]; g='ARC/arc2_holdout30'
rows=[]
for p in sorted((root/'evals/airv32').glob(f'*/quality_step_{quality_step}/step_5000/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; arm=p.parents[2].name
    rows.append({'arm':arm,**{f'pass@{k}':float(m[f'{g}/pass@{k}']) for k in (1,2,5,10,32)},
                 'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)})
def key(r): return tuple(r[f'pass@{k}'] for k in (2,1,5,10,32))+(r['cell_accuracy'],)
treatment=next(r for r in rows if r['arm']==winner)
control=max((r for r in rows if r['arm']!=winner),key=key)
passed=key(treatment)>key(control)
summary={'paper':'RemeDi','source_checkpoint_update':False,'quality_step':quality_step,
         'heldout_support_gate':json.loads((root/'train/summary.json').read_text())['quality_gate'],
         'airv8_screen':json.loads((root/'airv8_summary.json').read_text()),
         'airv32_rows':rows,'airv32_treatment':treatment,
         'airv32_best_compute_matched_control':control,
         'airv32_confirmation_passed':passed,
         'next_step':('trajectory RL of confidence plus token policy' if passed else 'reject RemeDi head for RL')}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
(root/('REMEDI_RL_PRECURSOR_PASSED' if passed else 'REMEDI_RL_PRECURSOR_REJECTED')).touch()
print(json.dumps(summary,indent=2,sort_keys=True))
PY_FINAL

touch "$RUN_ROOT/REMEDI_CONFIDENCE_COMPLETE"
echo "[$(date -Is)] RemeDi confidence precursor screen complete"
