#!/usr/bin/env bash
set -euo pipefail

# ACL 2026 Lp-Reg adaptation for DRM.  This matched screen starts both arms
# from the already completed post-TTT checkpoint with the greatest AIRV-32
# oracle coverage.  The only treatment difference is selective forward-KL
# support preservation on low-probability actions from negative trajectories.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_lp_reg_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
ZVP_RUN="${DRM_ZVP_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_zvp_transfer_20260810}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_source_high_oracle_lp_reg_rl_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL32="${DRM_EVAL32:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
EVAL128="${DRM_EVAL128:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_DIAGNOSTICS="$CONJOINT_RUN/evals/post_ttt/source/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$ZVP_RUN/CONJOINT_RL_ZVP_TRANSFER_COMPLETE"; do
  echo "[$(date -Is)] waiting for serialized RL-ZVP transfer"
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

for path in "$SOURCE" "$SOURCE_CONFIG" "$SOURCE_DIAGNOSTICS" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing Lp-Reg input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_lp_reg_launcher.py tests/test_summarize_advantage_collapse.py \
    -k 'lp_reg or taco or generalized_view or advantage_collapse'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_lp_reg_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
"$PY" - "$CONJOINT_RUN" "$SOURCE_DIAGNOSTICS" <<'PY_SOURCE_GATE'
import json,sys
from pathlib import Path

root=Path(sys.argv[1]).resolve()
source_diagnostics=Path(sys.argv[2]).resolve()
paths=sorted((root/'evals/post_ttt').glob(
    '*/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json'
))
assert len(paths)==5, paths
oracle={}
for path in paths:
    payload=json.loads(path.read_text())
    assert len(payload['queries'])==272
    oracle[path.parts[-6]]=sum(
        row.get('correct_rank') is not None for row in payload['queries']
    )
assert source_diagnostics in paths
assert oracle['source']==48, oracle
assert oracle['source']==max(oracle.values()), oracle
PY_SOURCE_GATE

"$PY" - "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_DATA_GATE'
import json,sys
audit=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert audit['status']=='pass' and audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
assert manifest['num_aug']==0
assert manifest['task_groups']=={
    'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
    'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_DATA_GATE

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://aclanthology.org/2026.findings-acl.1209/
design=matched scalar generalized-GRPO versus scalar generalized-GRPO plus Lp-Reg
source_selection=label-informed global high-oracle diagnostic fixed before both RL arms
source_selection_scope=mechanistic follow-up only; not deployable and not an unbiased source comparison
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
source_oracle_queries=48/272 at AIRV-32 before this experiment
source_ttt_updates=6250
source_ttt_examples=100000 dynamic online complete augmentation
training_split=758 official support pairs only
evaluation_split=ARC-1.5 hard100 plus full ARC-AGI-2, 272 query outputs
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2 complete online views
gradient_boundaries=4
sft_coefficient=0.25
entropy_coefficient=0.001 matched in both arms
lp_reg_coefficient=1.0 treatment only
lp_reg_percentile=0.01
lp_reg_min_p_ratio=0.02
lp_reg_proxy=stopped current-policy distribution after min-p filtering and renormalization
lp_reg_scope=bottom-percentile selected actions from negative-advantage trajectories only
taco_diagnostics=true in both arms; telemetry only, alpha 0.01, suppression 0.9
primary_metric=combined pass@2; coverage diagnostic=combined and ARC-2 pass@32/oracle queries
eval_batch=$EVAL_BATCH selected by label-free throughput screen
EOF

validate_checkpoint() {
  local arm="$1" coefficient="$2"
  local out="$RUN_ROOT/arms/$arm"
  local checkpoint="$out/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$out/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$out/rl_run.json" "$SOURCE" "$SOURCE_SHA" \
    "$coefficient" <<'PY_VALIDATE'
import hashlib,json,math,sys,torch
from pathlib import Path
checkpoint,metadata_path,source,source_sha,coefficient=sys.argv[1:]
m=json.load(open(metadata_path)); coefficient=float(coefficient)
assert m['load_checkpoint']==source and int(m['steps'])==125
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert m['token_objective']=='reinforce' and int(m['policy_epochs'])==1
assert int(m['group_size'])==4 and int(m['augmentation_views'])==2
assert float(m['local_advantage_coef'])==1 and float(m['generalization_advantage_coef'])==1
assert float(m['sft_coef'])==0.25 and float(m['entropy_coef'])==0.001
assert float(m['lp_reg_coef'])==coefficient
assert float(m['lp_reg_percentile'])==0.01 and float(m['lp_reg_min_p_ratio'])==0.02
assert m['taco_diagnostics'] is True
assert float(m['taco_coef'])==0
assert float(m['taco_alpha'])==0.01 and float(m['taco_suppression'])==0.9
h=hashlib.sha256()
with open(source,'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
assert h.hexdigest()==source_sha
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
rows=[json.loads(line) for line in open(Path(metadata_path).parent/'training_metrics.jsonl')]
assert len(rows)==125 and rows[-1]['step']==125
for row in rows:
    assert math.isfinite(float(row['rl/lp_reg_loss']))
    for key in (
        'rl/taco_risky_positive_action_fraction',
        'rl/taco_positive_advantage_mass_risky_fraction',
        'rl/taco_positive_weight_mean',
        'rl/taco_minimum_weight',
    ):
        assert math.isfinite(float(row[key]))
if coefficient > 0:
    assert any(float(row.get('rl/lp_reg_active_action_fraction',0)) > 0 for row in rows)
PY_VALIDATE
}

train_arm() {
  local arm="$1" coefficient="$2"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$coefficient" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete Lp-Reg arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete Lp-Reg arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --lp-reg-coef "$coefficient" --lp-reg-percentile 0.01 \
      --lp-reg-min-p-ratio 0.02 \
      --taco-diagnostics \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_checkpoint "$arm" "$coefficient"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" views="$3"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(path.read_text()); views=int(sys.argv[3])
assert payload['checkpoint']==sys.argv[2] and int(payload['step'])==125
metrics=payload['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,views):
        assert math.isfinite(float(metrics[f'ARC/{group}/pass@{k}']))
queries=json.loads((path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
assert Counter(row['task_group'] for row in queries)=={'arc15_hard100':100,'arc2_full120':172}
if views == 128:
    raw=json.loads((path.parent/'evaluators/ARC/view_diagnostics.json').read_text())
    assert raw['contains_query_labels'] is False and raw['ranking_applied'] is False
    assert raw['record_count']==len(raw['records']) and raw['record_count']>=272
PY_METRICS
}

evaluate_arm() {
  local arm="$1" views="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$arm/airv$views"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
        "+evaluators.0.save_view_diagnostics=$([[ $views = 128 ]] && echo true || echo false)"
  fi
  metrics_valid "$metrics" "$checkpoint" "$views"
  if test "$views" = 128; then
    local evaluator_dir="$out/step_$RL_STEP/evaluators/ARC"
    "$PY" scripts/replay_arc_airv_prefixes.py \
      --view-diagnostics "$evaluator_dir/view_diagnostics.json" \
      --candidate-diagnostics "$evaluator_dir/candidate_diagnostics.json" \
      --prefix-budgets 8 16 32 64 128 \
      --output "$evaluator_dir/airv_prefix_replay.json"
  fi
}

train_arm scalar 0
train_arm lp_reg 1
for arm in scalar lp_reg; do
  "$PY" scripts/summarize_advantage_collapse.py \
    "$RUN_ROOT/arms/$arm/training_metrics.jsonl" \
    --output "$RUN_ROOT/arms/$arm/advantage_collapse_summary.json"
done
evaluate_arm scalar 32
evaluate_arm lp_reg 32

CONTROL_DIAGNOSTICS="$RUN_ROOT/evals/scalar/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
TREATMENT_DIAGNOSTICS="$RUN_ROOT/evals/lp_reg/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$CONTROL_DIAGNOSTICS" --treatment "$TREATMENT_DIAGNOSTICS" \
  --paired-samples 50000 --seed 20260810 \
  --output "$RUN_ROOT/analysis/lp_reg_minus_scalar_candidate_ranks.json"

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); result={'format_version':1,'status':'airv32_complete','paper':'ACL 2026 Findings 1209','arms':{},'training_diagnostics':{}}
for arm in ('scalar','lp_reg'):
    path=root/f'evals/{arm}/airv32/step_125/metrics.json'
    m=json.load(open(path))['metrics']
    d=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))
    result['arms'][arm]={
        'combined_pass@1':m['ARC/pass@1'],'combined_pass@2':m['ARC/pass@2'],
        'combined_pass@5':m['ARC/pass@5'],'combined_pass@10':m['ARC/pass@10'],
        'combined_pass@32':m['ARC/pass@32'],
        'arc15_pass@2':m['ARC/arc15_hard100/pass@2'],
        'arc15_pass@32':m['ARC/arc15_hard100/pass@32'],
        'arc2_pass@2':m['ARC/arc2_full120/pass@2'],
        'arc2_pass@32':m['ARC/arc2_full120/pass@32'],
        'cell_accuracy':m['all']['accuracy'],
        'oracle_queries':sum(row.get('correct_rank') is not None for row in d['queries']),
    }
    collapse=json.load(open(root/f'arms/{arm}/advantage_collapse_summary.json'))
    taco=collapse['taco_positive_credit_diagnostic']['promotion_gate']
    result['training_diagnostics'][arm]={
        'taco_status':taco['status'],
        'taco_observed_steps':taco['observed_steps'],
        'taco_criteria':taco['criteria'],
    }
control=result['arms']['scalar']; treatment=result['arms']['lp_reg']
result['delta']={key:treatment[key]-control[key] for key in control}
result['airv128_gate_passed']=any(result['delta'][key] > 0 for key in (
    'combined_pass@2','combined_pass@32','arc2_pass@2','arc2_pass@32','oracle_queries'))
result['taco_factorial_gate_passed']=any(
    diagnostic['taco_status']=='promote_matched_factorial'
    for diagnostic in result['training_diagnostics'].values()
)
result['taco_factorial_gate_protocol']=(
    'promote only when either fixed matched arm has at least 25 updates and '
    'median risky positive-action fraction plus affected positive-advantage '
    'mass are both at least 0.01; this gate never changes the current run'
)
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY_SUMMARY

if "$PY" -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["airv128_gate_passed"])' "$RUN_ROOT/summary.json"; then
  evaluate_arm scalar 128
  evaluate_arm lp_reg 128
fi

touch "$RUN_ROOT/LP_REG_RL_COMPLETE"
echo "[$(date -Is)] Lp-Reg matched high-oracle screen complete"
