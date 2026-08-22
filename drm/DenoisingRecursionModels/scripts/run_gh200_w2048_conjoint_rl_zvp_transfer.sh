#!/usr/bin/env bash
set -euo pipefail

# Equation-5-faithful zero-variance exact-credit follow-up to the matched
# ordinary/conjoint generalized-GRPO factorial.  The already completed scalar
# arms are reused as controls.  Each source receives the paper-reference
# alpha=0.1 continuation and a prespecified alpha=1.0 DRM-scale adaptation;
# neither source nor alpha is selected from query performance for AIRV-32.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint_rl_zvp_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_rl_zvp_transfer_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL32="${DRM_EVAL32:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
EVAL128="${DRM_EVAL128:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"
ARMS=(matched_control input_denoising_lite_annealed_aux)
ALPHA_LABELS=(alpha0p1 alpha1p0)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched conjoint-by-RL factorial"
  sleep 60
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
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/interaction_summary.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing RL-ZVP input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'rl_zvp or binary_sign or advantage_collapse'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_conjoint_rl_zvp_transfer.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCES'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
for shell_name,arm in (
    ('CONTROL','matched_control'),
    ('CONJOINT','input_denoising_lite_annealed_aux'),
):
    row=rows[arm]
    print(shell_name+'_SOURCE='+shlex.quote(row['checkpoint']))
    print(shell_name+'_SOURCE_CONFIG='+shlex.quote(row['source_config']))
    print(shell_name+'_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCES
)"

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2509.21880
design=matched ordinary/conjoint source by scalar generalized-GRPO/RL-ZVP exact credit and prespecified alpha
source_selection=query-label-free; both sources always retained
training_split=758 official support pairs; dynamic online complete augmentation
query_split=272 official query outputs; AIRV-32 gate then matched AIRV-128 confirmation
eval_batch=$EVAL_BATCH selected by label-free throughput screen
rl_zvp_exact_coefficient=1.0
rl_zvp_alpha_values=0.1,1.0
rl_zvp_alpha_0.1_role=paper reference configuration
rl_zvp_alpha_1.0_role=prespecified DRM-scale adaptation for vocabulary entropy <= log(13)
paper_reference_alpha=0.1
mixed_exact_groups=ordinary exact-GRPO trajectory advantage
homogeneous_exact_groups=entropy-guided token advantages over valid selected actions
entropy_scope=all valid token actions across four retained denoising boundaries
padding_policy=excluded from entropy maximum and policy loss
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=within-source change in combined and ARC-AGI-2 pass@2 versus matched scalar RL
EOF

alpha_value() {
  case "$1" in
    alpha0p1) echo 0.1 ;;
    alpha1p0) echo 1.0 ;;
    *) echo "unknown RL-ZVP alpha label: $1" >&2; return 2 ;;
  esac
}

validate_checkpoint() {
  local alpha_label="$1" arm="$2" source="$3" source_sha="$4"
  local alpha; alpha="$(alpha_value "$alpha_label")"
  local out="$RUN_ROOT/arms/${alpha_label}_${arm}"
  local checkpoint="$out/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$out/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$out/rl_run.json" "$source" "$source_sha" "$alpha" <<'PY_VALIDATE'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,expected_sha,alpha=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source and int(m['steps'])==125
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert m['token_objective']=='reinforce' and int(m['policy_epochs'])==1
assert float(m['rl_zvp_exact_coef'])==1.0 and float(m['rl_zvp_alpha'])==float(alpha)
assert float(m['lp_reg_coef'])==0.0
assert float(m['binary_sign_exact_coef'])==0 and float(m['pass_at_k_exact_coef'])==0
assert m['rl_zvp_estimator']=='mixed_group_exact_grpo_else_entropy_guided_token_advantage'
h=hashlib.sha256()
with open(source,'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
assert h.hexdigest()==expected_sha
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
PY_VALIDATE
}

train_arm() {
  local alpha_label="$1" arm="$2" source="$3" source_config="$4" source_sha="$5"
  local alpha; alpha="$(alpha_value "$alpha_label")"
  local out="$RUN_ROOT/arms/${alpha_label}_${arm}"
  if validate_checkpoint "$alpha_label" "$arm" "$source" "$source_sha" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete RL-ZVP alpha=$alpha arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete RL-ZVP arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$source_config" --load-checkpoint "$source" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${alpha_label}_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --rl-zvp-exact-coef 1 --rl-zvp-alpha "$alpha" \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_checkpoint "$alpha_label" "$arm" "$source" "$source_sha"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); p=json.loads(path.read_text())
assert p['checkpoint']==sys.argv[2] and int(p['step'])==int(sys.argv[3])
views=int(sys.argv[4]); m=p['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,views):
        assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
queries=json.loads((path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
assert Counter(row['task_group'] for row in queries)=={'arc15_hard100':100,'arc2_full120':172}
if views == 128:
    raw=json.loads((path.parent/'evaluators/ARC/view_diagnostics.json').read_text())
    assert raw['contains_query_labels'] is False and raw['ranking_applied'] is False
    assert raw['record_count']==len(raw['records']) and raw['record_count']>=272
PY_METRICS
}

evaluate_one() {
  local label="$1" views="$2" checkpoint="$3" step="$4" config="$5"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step" "$views" 2>/dev/null; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
        "+evaluators.0.save_view_diagnostics=$([[ $views = 128 ]] && echo true || echo false)"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
  if test "$views" = 128; then
    local evaluator_dir="$out/step_$step/evaluators/ARC"
    "$PY" scripts/replay_arc_airv_prefixes.py \
      --view-diagnostics "$evaluator_dir/view_diagnostics.json" \
      --candidate-diagnostics "$evaluator_dir/candidate_diagnostics.json" \
      --prefix-budgets 8 16 32 64 128 \
      --output "$evaluator_dir/airv_prefix_replay.json"
  fi
}

for alpha_label in "${ALPHA_LABELS[@]}"; do
  train_arm "$alpha_label" matched_control "$CONTROL_SOURCE" \
    "$CONTROL_SOURCE_CONFIG" "$CONTROL_SHA"
  train_arm "$alpha_label" input_denoising_lite_annealed_aux \
    "$CONJOINT_SOURCE" "$CONJOINT_SOURCE_CONFIG" "$CONJOINT_SHA"
done

for alpha_label in "${ALPHA_LABELS[@]}"; do
  for arm in "${ARMS[@]}"; do
    "$PY" scripts/summarize_advantage_collapse.py \
      "$RUN_ROOT/arms/${alpha_label}_${arm}/training_metrics.jsonl" \
      --output "$RUN_ROOT/arms/${alpha_label}_${arm}/advantage_collapse_summary.json"
  done
done

for alpha_label in "${ALPHA_LABELS[@]}"; do
  for arm in "${ARMS[@]}"; do
    config="$CONTROL_CONFIG"; test "$arm" = input_denoising_lite_annealed_aux && config="$CONJOINT_CONFIG"
    evaluate_one "zvp_${alpha_label}_$arm" 32 \
      "$RUN_ROOT/arms/${alpha_label}_${arm}/step_$RL_STEP" "$RL_STEP" "$config"
  done
done

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial=map(Path,sys.argv[1:]); rows=[]
for alpha_label,alpha in (('alpha0p1',0.1),('alpha1p0',1.0)):
  for arm in ('matched_control','input_denoising_lite_annealed_aux'):
    scalar=json.load(open(factorial/f'evals/{arm}/airv32/step_125/metrics.json'))['metrics']
    zvp=json.load(open(root/f'evals/zvp_{alpha_label}_{arm}/airv32/step_125/metrics.json'))['metrics']
    row={'source':arm,'alpha_label':alpha_label,'alpha':alpha}
    for method,metrics in (('scalar',scalar),('zvp',zvp)):
      row[method]={
            'combined_pass@2':metrics['ARC/pass@2'],
            'arc15_pass@2':metrics['ARC/arc15_hard100/pass@2'],
            'arc2_pass@2':metrics['ARC/arc2_full120/pass@2'],
            'combined_pass@32':metrics['ARC/pass@32'],
            'arc2_pass@32':metrics['ARC/arc2_full120/pass@32'],
            'cell_accuracy':metrics['all']['accuracy'],
      }
    row['delta']={key:row['zvp'][key]-row['scalar'][key] for key in row['scalar']}
    rows.append(row)
alpha_gates={label:any(
    row['alpha_label']==label and (
      row['delta']['combined_pass@2']>0 or row['delta']['arc2_pass@2']>0
    ) for row in rows
  ) for label in ('alpha0p1','alpha1p0')}
summary={'format_version':2,'status':'airv32_complete','paper':'arXiv:2509.21880',
 'design':'matched scalar generalized-GRPO versus pure RL-ZVP alpha 0.1 and 1.0 on both TTT sources',
 'alpha_roles':{'alpha0p1':'paper reference','alpha1p0':'prespecified DRM-scale adaptation'},
 'rows':rows,'airv128_gate_by_alpha':alpha_gates,
 'airv128_gate_is_query_label_informed_screen':True}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

for alpha_label in "${ALPHA_LABELS[@]}"; do
  RUN128="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["airv128_gate_by_alpha"][sys.argv[2]] else "false")' "$RUN_ROOT/airv32_summary.json" "$alpha_label")"
  if test "$RUN128" != true; then
    continue
  fi
  for arm in "${ARMS[@]}"; do
    config="$CONTROL_CONFIG"; test "$arm" = input_denoising_lite_annealed_aux && config="$CONJOINT_CONFIG"
    evaluate_one "scalar_$arm" 128 "$FACTORIAL_RUN/arms/$arm/step_$RL_STEP" "$RL_STEP" "$config"
    evaluate_one "zvp_${alpha_label}_$arm" 128 \
      "$RUN_ROOT/arms/${alpha_label}_${arm}/step_$RL_STEP" "$RL_STEP" "$config"
  done
done

touch "$RUN_ROOT/CONJOINT_RL_ZVP_TRANSFER_COMPLETE"
echo "[$(date -Is)] matched conjoint RL-ZVP transfer complete"
