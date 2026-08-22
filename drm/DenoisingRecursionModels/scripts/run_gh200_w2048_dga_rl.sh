#!/usr/bin/env bash
set -euo pipefail

# Learned terminal-energy DGA versus a compute-matched raw-reward Gibbs
# control.  Both arms use identical rollouts, forward-corruption samples,
# frozen-reference KL, optimizer budget, and evaluation protocol.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dga_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
UDM_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809"
CT_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_continuous_time_rtg_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_dga_rl_20260809}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-200}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-8}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-2}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-820081}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(25 50 75 100 125 150 175 200)
ARMS=(energy raw_reward)

if test "$RL_STEPS" -ne 200; then
  echo "This prespecified pilot requires DRM_RL_STEPS=200; got $RL_STEPS" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The CT launcher is itself serialized after UDM and writes exactly one of
# these terminal markers. Thus this pilot cannot jump ahead of the existing
# path-critic, pairwise-DPO, UDM, or continuous-time decisions.
while ! test -f "$CT_RUN/CONTINUOUS_TIME_RTG_RL_COMPLETE" \
  && ! test -f "$CT_RUN/CONTINUOUS_TIME_RTG_SKIPPED"; do
  echo "[$(date -Is)] waiting for existing post-conjoint RL queue"
  sleep 60
done

if ! test -f "$RUN_ROOT/DGA_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py tests/test_drm_rl.py -k dga
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  bash -n scripts/run_gh200_w2048_dga_rl.sh
  touch "$RUN_ROOT/DGA_PREFLIGHT_COMPLETE"
fi

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$PRIOR_RUN/winner.json" \
  "$UDM_RUN/winner.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''):
        h.update(chunk)
print(h.hexdigest())
PY_SHA
)"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
protocol=Diffusion-Gibbs Alignment learned terminal energy versus raw verifier reward Gibbs weights
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=energy raw_reward
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
dga_energy_hidden_size=256
dga_energy_learning_rate=3e-4
dga_energy_epochs=1
dga_energy_beta=1.0
dga_min_reward_gap=1e-6
dga_temperature=1.0
dga_weight_clip_factor=2.0
dga_kl_coefficient=0.01
dga_uniform_mask_samples=3
dga_reference=frozen exact source model
dga_reference_update=none; frozen for complete run
dga_temperature_schedule=fixed at 1.0; ESS diagnostic only
dga_candidate_estimator=full group weighted expectation; no categorical resampling
dga_deployment_head=false
sft_coefficient=0.25
rl_seed=$RL_SEED
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell within each arm
confirmation=random AIRV128 for each arm winner
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
paper=https://aclanthology.org/2026.acl-long.2131/
EOF

validate_checkpoint() {
  local arm="$1" checkpoint="$2" step="$3"
  test -s "$checkpoint" || return 1
  test -s "$RUN_ROOT/$arm/training_metrics.jsonl" || return 1
  "$PY" - "$arm" "$checkpoint" "$RUN_ROOT/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" <<'PY_CHECKPOINT'
import json,sys,torch
arm,checkpoint,metadata_path,source,step,total=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='energy-ranked weighted diffusion Gibbs alignment'
assert m['token_objective']=='dga' and m['dga_weight_source']==arm
assert int(m['policy_epochs'])==1 and int(m['dga_mask_samples'])==3
assert m['dga_timestep_region']=='uniform'
assert m['dga_reference']=='frozen_exact_source_model'
assert m['dga_reference_update']=='none_frozen_for_complete_run'
assert m['dga_temperature_schedule']=='fixed_prespecified'
assert m['dga_candidate_estimator']=='full_group_weighted_expectation'
assert m['dga_deployment_head'] is False
assert float(m['dga_kl_coef'])==0.01
assert float(m['position_coef'])==0 and float(m['entropy_coef'])==0
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
assert 'model_state_dict' in x
PY_CHECKPOINT
  if test "$arm" = energy; then
    test -s "$RUN_ROOT/$arm/dga_energy_step_$step.pt"
  fi
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); m=x['metrics']
for k in (1,2,5,10,views):
    assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local arm="$1" views="$2" checkpoint="$3" step="$4"
  local out="$RUN_ROOT/evals/$arm/random/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/DGA_CUDA_SMOKE_COMPLETE"; then
  for arm in "${ARMS[@]}"; do
    smoke="$RUN_ROOT/smoke_$arm"
    rm -rf "$smoke"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name "dga_${arm}_width2048_smoke" --steps 1 \
        --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
        --token-objective dga --dga-weight-source "$arm" \
        --dga-energy-hidden-size 256 --dga-energy-learning-rate 3e-4 \
        --dga-energy-epochs 1 --dga-energy-beta 1.0 \
        --dga-min-reward-gap 1e-6 --dga-temperature 1.0 \
        --dga-weight-clip-factor 2.0 --dga-kl-coef 0.01 \
        --dga-mask-samples 3 --optimizer adam_atan2 \
        --learning-rate "$RL_LR" --sft-coef 0.25 --position-coef 0 \
        --entropy-coef 0 --gradient-boundaries 1 --checkpoint-interval 1 \
        --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
        --disable-compile --wandb-mode disabled
    test -s "$smoke/step_1" && test -s "$smoke/training_metrics.jsonl"
    "$PY" - "$smoke/training_metrics.jsonl" "$arm" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
assert rows[0]['dga/raw_reward_weighting']==(sys.argv[2]=='raw_reward')
assert 'dga/energy_weight_ess' in rows[0]
PY_SMOKE
  done
  touch "$RUN_ROOT/DGA_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  mkdir -p "$RUN_ROOT/$arm"
  if ! validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$RL_STEPS" \
    "$RL_STEPS" 2>/dev/null; then
    if test -e "$RUN_ROOT/$arm/rl_run.json"; then
      echo "incomplete DGA arm exists; refusing overwrite: $arm" >&2
      exit 1
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/$arm" \
        --run-name "drm_w2048_ttt5k_dga_${arm}_g4_v2_b8_s200_seed820081" \
        --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
        --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
        --augmentation-view-mode full --token-objective dga \
        --dga-weight-source "$arm" --dga-energy-hidden-size 256 \
        --dga-energy-learning-rate 3e-4 --dga-energy-epochs 1 \
        --dga-energy-beta 1.0 --dga-min-reward-gap 1e-6 \
        --dga-temperature 1.0 --dga-weight-clip-factor 2.0 \
        --dga-kl-coef 0.01 --dga-mask-samples 3 \
        --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
        --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
        --checkpoint-interval 25 --checkpoint-keep 8 --max-grad-norm 1.0 \
        --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$step" "$step"
    evaluate_one "$arm" 32 "$RUN_ROOT/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$UDM_RUN" <<'PY_SELECT'
import json,statistics,sys
from pathlib import Path
root,prior,udm=map(Path,sys.argv[1:]); summaries={}
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
for arm in ('energy','raw_reward'):
    eval_rows=[]
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        eval_rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
    history=[json.loads(line) for line in (root/arm/'training_metrics.jsonl').read_text().splitlines()]
    tail=history[-50:]
    diagnostics={
        'steps_recorded':len(history),
        'tail_steps':[tail[0]['step'],tail[-1]['step']],
        'tail_mean_ess':statistics.fmean(r['dga/energy_weight_ess'] for r in tail),
        'tail_mean_weight_entropy_fraction':statistics.fmean(r['dga/energy_weight_entropy_fraction'] for r in tail),
        'tail_mean_weight_max':statistics.fmean(r['dga/energy_weight_max'] for r in tail),
        'tail_mean_clipped_fraction':statistics.fmean(r['dga/energy_weight_clipped_fraction'] for r in tail),
    }
    if arm=='energy':
        paired=[r for r in tail if r['dga/energy_pair_count']>0]
        diagnostics['tail_steps_with_strict_pairs']=len(paired)
        diagnostics['tail_pair_weighted_ranking_accuracy']=(
            sum(r['dga/energy_ranking_accuracy']*r['dga/energy_pair_count'] for r in paired)
            / sum(r['dga/energy_pair_count'] for r in paired) if paired else None)
    summaries[arm]={'rows':eval_rows,'winner':max(eval_rows,key=key),'diagnostics':diagnostics}
payload={
    'protocol':'learned terminal-energy DGA versus raw-reward Gibbs weighting',
    'selection':'within-arm random AIRV32 pass@2, pass@1, pass@5, pass@10, cell',
    'arms':summaries,
    'baselines':{
        'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
        'generalized_reinforce':json.loads((prior/'winner.json').read_text()),
        'udm_grpo':json.loads((udm/'winner.json').read_text()),
    },
}
(root/'airv32_summary.json').write_text(json.dumps(payload,indent=2)+'\n')
for arm in ('energy','raw_reward'):
    (root/f'{arm}_winner.json').write_text(json.dumps(summaries[arm]['winner'],indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY_SELECT

for arm in "${ARMS[@]}"; do
  WIN_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/${arm}_winner.json")"
  evaluate_one "$arm" 128 "$RUN_ROOT/$arm/step_$WIN_STEP" "$WIN_STEP"
  for views in 32 128; do
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$PRIOR_RUN/evals/random_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$RUN_ROOT/evals/$arm/random/airv$views/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --output "$RUN_ROOT/control_vs_${arm}_winner_airv$views.json"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_FINAL'
import json,sys
from pathlib import Path
root,prior=map(Path,sys.argv[1:]); summary=json.loads((root/'airv32_summary.json').read_text())
def eval_row(arm,views):
    winner=summary['arms'][arm]['winner']; step=winner['rl_step']
    x=json.loads((root/f'evals/{arm}/random/airv{views}/step_{step}/metrics.json').read_text())
    m=x['metrics']
    return {f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,views)} | {'cell_accuracy':m['all']['accuracy']}
energy128=eval_row('energy',128); raw128=eval_row('raw_reward',128)
control32=summary['baselines']['control']
control128=json.loads((prior/'evals/random_control/airv128/step_5000/metrics.json').read_text())['metrics']
control128_p2=control128['ARC/arc2_holdout30/pass@2']
ed=summary['arms']['energy']['diagnostics']; rd=summary['arms']['raw_reward']['diagnostics']
promotion={
 'no_pass2_regression_airv32':summary['arms']['energy']['winner']['pass@2']>=control32['pass@2'],
 'no_pass2_regression_airv128':energy128['pass@2']>=control128_p2,
 'energy_ess_exceeds_raw_reward':ed['tail_mean_ess']>rd['tail_mean_ess'],
 'energy_ranking_above_chance':ed['tail_pair_weighted_ranking_accuracy'] is not None and ed['tail_pair_weighted_ranking_accuracy']>0.5,
}
payload={**summary,'airv128':{'energy':energy128,'raw_reward':raw128,
 'control_pass@2':control128_p2},'promotion_gate':promotion,
 'promote':all(promotion.values())}
(root/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY_FINAL

"$PY" - "$RUN_ROOT" <<'PY_PRUNE'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); report={}
for arm in ('energy','raw_reward'):
    winner=json.loads((root/f'{arm}_winner.json').read_text())['rl_step']; keep={winner,200}; removed=[]
    for path in sorted((root/arm).glob('step_*')):
        step=int(path.name.split('_')[-1])
        if step not in keep and path.is_file():
            removed.append({'step':step,'path':str(path),'bytes':path.stat().st_size}); path.unlink()
    for path in sorted((root/arm).glob('dga_energy_step_*.pt')):
        step=int(path.stem.rsplit('_',1)[1])
        if step not in keep:
            removed.append({'step':step,'path':str(path),'bytes':path.stat().st_size}); path.unlink()
    report[arm]={'kept_steps':sorted(keep),'removed':removed,
                 'removed_bytes':sum(row['bytes'] for row in removed)}
(root/'checkpoint_pruning.json').write_text(json.dumps(report,indent=2)+'\n')
PY_PRUNE

touch "$RUN_ROOT/DGA_RL_COMPLETE"
echo "[$(date -Is)] DGA learned-energy/raw-reward comparison complete"
