#!/usr/bin/env bash
set -Eeuo pipefail

# Direct transfer of the best W2048 full-transform GeMPO treatment to the
# replicated W1280 step-1.6M + 25k-example Muon-TTT sources.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_SEED="${DRM_SOURCE_SEED:?set DRM_SOURCE_SEED to 0 or 1}"
RL_SEED="${DRM_RL_SEED:?set DRM_RL_SEED}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
RL_STEPS="${DRM_RL_STEPS:-25}"
RL_LR="${DRM_RL_LR:-1.5e-6}"
POLICY_EPOCHS="${DRM_POLICY_EPOCHS:-1}"
CHECKPOINT_INTERVAL="${DRM_CHECKPOINT_INTERVAL:-$RL_STEPS}"
CHECKPOINT_KEEP="${DRM_CHECKPOINT_KEEP:-1}"
EVAL_STEPS="${DRM_EVAL_STEPS:-$RL_STEPS}"
PROMPT_BATCH="${DRM_PROMPT_BATCH:-16}"
AUGMENTATION_VIEWS="${DRM_AUGMENTATION_VIEWS:-2}"
AUGMENTATION_VIEW_MODE="${DRM_AUGMENTATION_VIEW_MODE:-full}"
BOUNDARY_SELECTION="${DRM_BOUNDARY_SELECTION:-random_uniform_all}"
VIEW_CREDIT_MODE="${DRM_VIEW_CREDIT_MODE:-transform_pooled}"
GENERALIZATION_COEF="${DRM_GENERALIZATION_COEF:-0}"
TOKEN_OBJECTIVE="${DRM_TOKEN_OBJECTIVE:-gempo}"
GRADIENT_BOUNDARIES="${DRM_GRADIENT_BOUNDARIES:-1}"
SFT_COEF="${DRM_SFT_COEF:-0}"
POSITION_COEF="${DRM_POSITION_COEF:-0}"
ENTROPY_COEF="${DRM_ENTROPY_COEF:-0}"
EXACT_REWARD_MODE="${DRM_EXACT_REWARD_MODE:-decoded}"
HOLDER_P_START="${DRM_HOLDER_P_START:-}"
HOLDER_P_END="${DRM_HOLDER_P_END:-$HOLDER_P_START}"
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval
TTT_REPLICATION="$BASE/runs/drm_w1280_muon25k_seed1_replication_20260812/summary.json"
case "$SOURCE_SEED" in
  0)
    SOURCE_ROOT="$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811/final/muon_0015/checkpoints"
    SOURCE="$SOURCE_ROOT/step_830"
    SOURCE_SHA=3e6dc226569ed3796d1f1a26a5303b8072d1a6b0645d419c7737a655ad950ca4
    CONTROL="$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811/formal/selected/airv8/step_830/evaluators/ARC/candidate_diagnostics.json"
    ;;
  1)
    SOURCE_ROOT="$BASE/runs/drm_w1280_muon25k_seed1_replication_20260812/checkpoints"
    SOURCE="$SOURCE_ROOT/step_830"
    SOURCE_SHA=4e4097fa2d343c283ba412ec4f535a33322de48fabd775337bfe991f66c08b9a
    CONTROL="$BASE/runs/drm_w1280_muon25k_seed1_replication_20260812/eval_airv8/step_830/evaluators/ARC/candidate_diagnostics.json"
    ;;
  *) echo "invalid source seed: $SOURCE_SEED" >&2; exit 2 ;;
esac

for path in "$PY" "$SOURCE" "$SOURCE_ROOT/all_config.yaml" "$CONTROL" "$TTT_REPLICATION"; do
  test -s "$path" || { echo "missing W1280 source artifact: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
mkdir -p "$RUN/arm" "$RUN/eval_airv8" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

"$PY" - "$TTT_REPLICATION" "$SOURCE_SEED" "$SOURCE" "$SOURCE_SHA" <<'PY_SOURCE'
import hashlib,json,sys
from pathlib import Path
x=json.load(open(sys.argv[1])); seed=int(sys.argv[2]); source=Path(sys.argv[3]); sha=sys.argv[4]
assert x['status']=='complete' and x['scope']=='reduced dev50 AIRV-8 only'
row=next(r for r in x['rows'] if r['tag']==f'seed{seed}')
assert Path(row['checkpoint'])==source and row['checkpoint_sha256']==sha
assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
assert row['combined']['pass@2']==0.31
PY_SOURCE

if ! test -s "$RUN/arm/step_$RL_STEPS"; then
  test ! -e "$RUN/arm/rl_run.json" || { echo "refusing incomplete W1280 trajectory" >&2; exit 1; }
  EXTRA_ARGS=()
  if test -n "$HOLDER_P_START"; then
    EXTRA_ARGS+=(--holder-p-start "$HOLDER_P_START" --holder-p-end "$HOLDER_P_END"
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4)
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py --source-config "$SOURCE_ROOT/all_config.yaml" \
      --load-checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/arm" \
      --run-name "w1280_seed${SOURCE_SEED}_${TOKEN_OBJECTIVE}_v${AUGMENTATION_VIEWS}_${VIEW_CREDIT_MODE}_${BOUNDARY_SELECTION}_rlseed${RL_SEED}" \
      --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" --prompt-batch-size "$PROMPT_BATCH" --group-size 4 \
      --augmentation-views "$AUGMENTATION_VIEWS" --augmentation-view-mode "$AUGMENTATION_VIEW_MODE" \
      --view-credit-mode "$VIEW_CREDIT_MODE" --view-pool-normalization group_std \
      --generalization-advantage-coef "$GENERALIZATION_COEF" --local-advantage-coef 1 \
      --gradient-boundaries "$GRADIENT_BOUNDARIES" --gradient-boundary-selection "$BOUNDARY_SELECTION" \
      --wd1-mask-samples 1 --optimizer adamw --learning-rate "$RL_LR" \
      --sft-coef "$SFT_COEF" --position-coef "$POSITION_COEF" --entropy-coef "$ENTROPY_COEF" \
      --exact-reward-mode "$EXACT_REWARD_MODE" --on-policy-elbo-coef 0 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --checkpoint-interval "$CHECKPOINT_INTERVAL" --checkpoint-keep "$CHECKPOINT_KEEP" --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --token-objective "$TOKEN_OBJECTIVE" \
      --gempo-temperature 2 --gempo-negative-floor 0 \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online "${EXTRA_ARGS[@]}"
fi
if test -n "$HOLDER_P_START"; then
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$RUN/arm/step_$RL_STEPS" \
    --metadata "$RUN/arm/rl_run.json" --metrics "$RUN/arm/training_metrics.jsonl" \
    --objective holder --expected-checkpoint-step "$RL_STEPS" \
    --expected-total-steps "$RL_STEPS" \
    --expected-optimizer-updates "$((RL_STEPS * POLICY_EPOCHS))" \
    --output "$RUN/arm/activity_audit.json"
fi

for EVAL_STEP in $EVAL_STEPS; do
  case "$EVAL_STEP" in (*[!0-9]*|'') echo "invalid eval step: $EVAL_STEP" >&2; exit 2;; esac
  test "$EVAL_STEP" -le "$RL_STEPS" || { echo "eval step exceeds RL steps: $EVAL_STEP" >&2; exit 2; }
  CHECKPOINT="$RUN/arm/step_$EVAL_STEP"
  METRICS="$RUN/eval_airv8/step_$EVAL_STEP/metrics.json"
  test -s "$CHECKPOINT" || { echo "missing retained checkpoint for eval step $EVAL_STEP" >&2; exit 1; }
  if ! test -s "$METRICS"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
      --output-dir "$RUN/eval_airv8" --step "$EVAL_STEP" global_batch_size=128 \
      "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
  fi
done
CHECKPOINT="$RUN/arm/step_$RL_STEPS"
METRICS="$RUN/eval_airv8/step_$RL_STEPS/metrics.json"
"$PY" scripts/compare_arc_candidate_ranks.py --control "$CONTROL" \
  --treatment "$RUN/eval_airv8/step_$RL_STEPS/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN/source_vs_rl_paired_rank.json"

"$PY" - "$TTT_REPLICATION" "$SOURCE_SEED" "$RL_SEED" "$METRICS" "$CHECKPOINT" "$RUN" "$RL_STEPS" "$RL_LR" "$POLICY_EPOCHS" "$PROMPT_BATCH" "$AUGMENTATION_VIEWS" "$AUGMENTATION_VIEW_MODE" "$BOUNDARY_SELECTION" "$VIEW_CREDIT_MODE" "$GENERALIZATION_COEF" "$TOKEN_OBJECTIVE" "$GRADIENT_BOUNDARIES" "$SFT_COEF" "$POSITION_COEF" "$ENTROPY_COEF" "$EXACT_REWARD_MODE" "$HOLDER_P_START" "$HOLDER_P_END" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
base=json.load(open(sys.argv[1])); source_seed=int(sys.argv[2]); rl_seed=int(sys.argv[3])
metrics=Path(sys.argv[4]); checkpoint=Path(sys.argv[5]); root=Path(sys.argv[6])
rl_steps=int(sys.argv[7]); rl_lr=float(sys.argv[8]); policy_epochs=int(sys.argv[9])
prompt_batch=int(sys.argv[10]); augmentation_views=int(sys.argv[11]); augmentation_view_mode=sys.argv[12]
boundary_selection=sys.argv[13]; view_credit_mode=sys.argv[14]
generalization_coef=float(sys.argv[15]); token_objective=sys.argv[16]
gradient_boundaries=int(sys.argv[17]); sft_coef=float(sys.argv[18]); position_coef=float(sys.argv[19])
entropy_coef=float(sys.argv[20]); exact_reward_mode=sys.argv[21]
holder_p_start=None if not sys.argv[22] else float(sys.argv[22])
holder_p_end=None if not sys.argv[23] else float(sys.argv[23])
source=next(r for r in base['rows'] if r['tag']==f'seed{source_seed}')
m=json.load(open(metrics))['metrics']; q=json.load(open(metrics.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
result={f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,8)}
x={'status':'complete','scope':'reduced dev50 AIRV-8','source_seed':source_seed,'rl_seed':rl_seed,
 'objective':f'full-transform {view_credit_mode} {token_objective} W1280 transfer',
 'settings':{'steps':rl_steps,'policy_epochs':policy_epochs,
             'optimizer_updates':rl_steps*policy_epochs,
             'prompt_batch_size':prompt_batch,'group_size':4,
             'augmentation_views':augmentation_views,'augmentation_view_mode':augmentation_view_mode,
             'optimizer':'adamw','learning_rate':rl_lr,'token_objective':token_objective,
             'gradient_boundaries':gradient_boundaries,'gradient_boundary_selection':boundary_selection,
             'view_credit_mode':view_credit_mode,'generalization_advantage_coef':generalization_coef,
             'sft_coef':sft_coef,'position_coef':position_coef,'entropy_coef':entropy_coef,
             'exact_reward_mode':exact_reward_mode,
             'holder_p_start':holder_p_start,'holder_p_end':holder_p_end},
 'source':{'checkpoint':source['checkpoint'],'checkpoint_sha256':source['checkpoint_sha256'],
           'combined':source['combined'],'covered':source['covered']},
 'result':{'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
           'combined':result,
           'arc15_hard20':{f'pass@{k}':float(m[f'ARC/arc15_hard20/pass@{k}']) for k in (1,2,5,8)},
           'arc2_holdout30':{f'pass@{k}':float(m[f'ARC/arc2_holdout30/pass@{k}']) for k in (1,2,5,8)},
           'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':float(m['all']['shape_accuracy']),
           'covered':sum(r.get('correct_rank') is not None for r in q)},
 'delta_vs_source':{f'pass@{k}':result[f'pass@{k}']-float(source['combined'][f'pass@{k}']) for k in (1,2,5,8)}}
(root/'summary.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
print(json.dumps(x,indent=2,sort_keys=True))
PY_SUMMARY
find "$RUN/arm" -name 'training_state_step_*.pt' -delete
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"; touch "$RUN/COMPLETE"
