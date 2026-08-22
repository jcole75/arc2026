#!/usr/bin/env bash
set -euo pipefail

# Conditional paper-matched TACO follow-up.  The upstream telemetry gate is
# fixed before this launcher runs.  A failed gate writes a terminal skip result
# and releases the serialized queue without performing any optimizer update.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_taco_factorial_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
LP_RUN="${DRM_LP_RUN:-$BASE/runs/drm_w2048_source_high_oracle_lp_reg_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_source_high_oracle_taco_factorial_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL32="${DRM_EVAL32:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
EVAL128="${DRM_EVAL128:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$LP_RUN/LP_REG_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for Lp-Reg/TACO telemetry gate"
  sleep 60
done

LP_SUMMARY="$LP_RUN/summary.json"
test -s "$LP_SUMMARY" || { echo "missing Lp-Reg summary" >&2; exit 1; }
if ! "$PY" - "$LP_SUMMARY" <<'PY_GATE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['status']=='airv32_complete'
assert set(x['training_diagnostics'])=={'scalar','lp_reg'}
raise SystemExit(not bool(x['taco_factorial_gate_passed']))
PY_GATE
then
  "$PY" - "$LP_SUMMARY" "$RUN_ROOT/summary.json" <<'PY_SKIP'
import json,sys
from datetime import datetime,timezone
from pathlib import Path
source=json.load(open(sys.argv[1]))
result={
    'format_version':1,
    'status':'not_promoted',
    'reason':'upstream TACO positive-tail contamination gate did not pass',
    'optimizer_updates':0,
    'upstream_training_diagnostics':source['training_diagnostics'],
    'completed_at':datetime.now(timezone.utc).isoformat(),
}
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY_SKIP
  touch "$RUN_ROOT/TACO_FACTORIAL_COMPLETE"
  exit 0
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" \
  "$LP_RUN/arms/scalar/step_$RL_STEP" "$LP_RUN/arms/lp_reg/step_$RL_STEP" \
  "$LP_RUN/evals/scalar/airv32/step_$RL_STEP/metrics.json" \
  "$LP_RUN/evals/lp_reg/airv32/step_$RL_STEP/metrics.json"; do
  test -s "$path" || { echo "missing TACO factorial input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_taco_factorial_launcher.py \
    -k 'taco or lp_reg or generalized_view'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_taco_factorial_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2607.07976
design=conditional matched scalar/Lp-Reg/TACO/Lp-Reg+TACO two-by-two factorial
promotion_source=$LP_SUMMARY
promotion_rule=at least 25 updates and median risky positive-action fraction plus affected positive-advantage mass both at least 0.01 in either upstream arm
source_selection=label-informed global high-oracle mechanistic diagnostic; not deployable
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2 complete online views
gradient_boundaries=4
sft_coefficient=0.25
entropy_coefficient=0.001
taco_alpha=0.01
taco_suppression=0.9
evaluation_split=ARC-1.5 hard100 plus full ARC-AGI-2, 272 query outputs
EOF

validate_checkpoint() {
  local arm="$1" lp_coef="$2"
  local out="$RUN_ROOT/arms/$arm"
  local checkpoint="$out/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$out/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$out/rl_run.json" "$SOURCE" "$SOURCE_SHA" \
    "$lp_coef" <<'PY_VALIDATE'
import hashlib,json,math,sys,torch
from pathlib import Path
checkpoint,metadata_path,source,source_sha,lp_coef=sys.argv[1:]
m=json.load(open(metadata_path)); lp_coef=float(lp_coef)
assert m['load_checkpoint']==source and int(m['steps'])==125
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert m['token_objective']=='reinforce' and int(m['policy_epochs'])==1
assert m['reinforce_token_normalization']=='boundary_mean'
assert int(m['group_size'])==4 and int(m['augmentation_views'])==2
assert float(m['lp_reg_coef'])==lp_coef
assert float(m['taco_coef'])==1
assert float(m['taco_alpha'])==0.01 and float(m['taco_suppression'])==0.9
assert m['taco_diagnostics'] is True
h=hashlib.sha256()
with open(source,'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
assert h.hexdigest()==source_sha
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
rows=[json.loads(line) for line in open(Path(metadata_path).parent/'training_metrics.jsonl')]
assert len(rows)==125 and rows[-1]['step']==125
for row in rows:
    for key in ('rl/taco_policy_loss','rl/taco_risky_positive_action_fraction',
                'rl/taco_positive_advantage_mass_risky_fraction'):
        assert math.isfinite(float(row[key]))
PY_VALIDATE
}

train_arm() {
  local arm="$1" lp_coef="$2"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$lp_coef" 2>/dev/null; then return; fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete TACO arm: $out" >&2; exit 1;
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
      --lp-reg-coef "$lp_coef" --lp-reg-percentile 0.01 \
      --lp-reg-min-p-ratio 0.02 \
      --taco-coef 1 --taco-alpha 0.01 --taco-suppression 0.9 \
      --taco-diagnostics \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_checkpoint "$arm" "$lp_coef"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" views="$3"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1]); x=json.loads(p.read_text()); views=int(sys.argv[3])
assert x['checkpoint']==sys.argv[2] and int(x['step'])==125
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,views):
        assert math.isfinite(float(x['metrics'][f'ARC/{group}/pass@{k}']))
q=json.loads((p.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(q)==272
assert Counter(row['task_group'] for row in q)=={'arc15_hard100':100,'arc2_full120':172}
if views==128:
    raw=json.loads((p.parent/'evaluators/ARC/view_diagnostics.json').read_text())
    assert raw['contains_query_labels'] is False and raw['ranking_applied'] is False
PY_METRICS
}

checkpoint_for() {
  case "$1" in
    scalar|lp_reg) echo "$LP_RUN/arms/$1/step_$RL_STEP" ;;
    taco|lp_reg_taco) echo "$RUN_ROOT/arms/$1/step_$RL_STEP" ;;
    *) return 1 ;;
  esac
}

upstream_metrics() {
  echo "$LP_RUN/evals/$1/airv$2/step_$RL_STEP/metrics.json"
}

local_metrics() {
  echo "$RUN_ROOT/evals/$1/airv$2/step_$RL_STEP/metrics.json"
}

evaluate_arm() {
  local arm="$1" views="$2" checkpoint
  checkpoint="$(checkpoint_for "$arm")"
  if [[ "$arm" =~ ^(scalar|lp_reg)$ ]]; then
    local upstream; upstream="$(upstream_metrics "$arm" "$views")"
    if metrics_valid "$upstream" "$checkpoint" "$views" 2>/dev/null; then
      return
    fi
  fi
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

train_arm taco 0
train_arm lp_reg_taco 1
evaluate_arm taco 32
evaluate_arm lp_reg_taco 32

"$PY" - "$RUN_ROOT" "$LP_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,upstream=map(Path,sys.argv[1:])
def path_for(arm,views):
    paths=[]
    if arm in {'scalar','lp_reg'}:
        paths.append(upstream/f'evals/{arm}/airv{views}/step_125/metrics.json')
    paths.append(root/f'evals/{arm}/airv{views}/step_125/metrics.json')
    return next((p for p in paths if p.is_file()),None)
def row(arm,views):
    p=path_for(arm,views); assert p is not None
    x=json.loads(p.read_text()); m=x['metrics']
    d=json.loads((p.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())
    return {
        'checkpoint':x['checkpoint'],
        'combined_pass@1':m['ARC/pass@1'],'combined_pass@2':m['ARC/pass@2'],
        f'combined_pass@{views}':m[f'ARC/pass@{views}'],
        'arc2_pass@2':m['ARC/arc2_full120/pass@2'],
        f'arc2_pass@{views}':m[f'ARC/arc2_full120/pass@{views}'],
        'cell_accuracy':m['all']['accuracy'],
        'oracle_queries':sum(q.get('correct_rank') is not None for q in d['queries']),
    }
arms={name:row(name,32) for name in ('scalar','lp_reg','taco','lp_reg_taco')}
def delta(treatment,control):
    return {key:treatment[key]-control[key] for key in control if key!='checkpoint'}
deltas={'taco_minus_scalar':delta(arms['taco'],arms['scalar']),
        'lp_reg_taco_minus_lp_reg':delta(arms['lp_reg_taco'],arms['lp_reg'])}
gate_keys=('combined_pass@2','combined_pass@32','arc2_pass@2','arc2_pass@32','oracle_queries')
result={'format_version':1,'status':'airv32_complete','arms':arms,'deltas':deltas,
        'airv128_gate_passed':any(d[key]>0 for d in deltas.values() for key in gate_keys),
        'selection':'report complete preregistered factorial; no query-label arm selection'}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY_SUMMARY

if "$PY" -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["airv128_gate_passed"])' "$RUN_ROOT/summary.json"; then
  for arm in scalar lp_reg taco lp_reg_taco; do evaluate_arm "$arm" 128; done
  "$PY" - "$RUN_ROOT" "$LP_RUN" <<'PY_AIRV128_SUMMARY'
import json,sys
from pathlib import Path
root,upstream=map(Path,sys.argv[1:])
def path_for(arm):
    candidates=[]
    if arm in {'scalar','lp_reg'}:
        candidates.append(upstream/f'evals/{arm}/airv128/step_125/metrics.json')
    candidates.append(root/f'evals/{arm}/airv128/step_125/metrics.json')
    return next(path for path in candidates if path.is_file())
def row(arm):
    path=path_for(arm); payload=json.loads(path.read_text()); metrics=payload['metrics']
    diagnostics=json.loads(
        (path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text()
    )
    return {
        'checkpoint':payload['checkpoint'],
        'combined_pass@1':metrics['ARC/pass@1'],
        'combined_pass@2':metrics['ARC/pass@2'],
        'combined_pass@5':metrics['ARC/pass@5'],
        'combined_pass@10':metrics['ARC/pass@10'],
        'combined_pass@128':metrics['ARC/pass@128'],
        'arc15_pass@2':metrics['ARC/arc15_hard100/pass@2'],
        'arc15_pass@128':metrics['ARC/arc15_hard100/pass@128'],
        'arc2_pass@2':metrics['ARC/arc2_full120/pass@2'],
        'arc2_pass@128':metrics['ARC/arc2_full120/pass@128'],
        'cell_accuracy':metrics['all']['accuracy'],
        'oracle_queries':sum(
            query.get('correct_rank') is not None
            for query in diagnostics['queries']
        ),
    }
arms={name:row(name) for name in ('scalar','lp_reg','taco','lp_reg_taco')}
def delta(treatment,control):
    return {
        key:treatment[key]-control[key]
        for key in control
        if key != 'checkpoint'
    }
result={
    'format_version':1,
    'status':'airv128_complete',
    'arms':arms,
    'deltas':{
        'taco_minus_scalar':delta(arms['taco'],arms['scalar']),
        'lp_reg_taco_minus_lp_reg':delta(
            arms['lp_reg_taco'],arms['lp_reg']
        ),
    },
    'selection':'report complete preregistered factorial; no query-label arm selection',
}
(root/'airv128_summary.json').write_text(json.dumps(result,indent=2)+'\n')
summary=json.loads((root/'summary.json').read_text())
summary['status']='airv128_complete'
summary['airv128_summary']='airv128_summary.json'
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY_AIRV128_SUMMARY
fi

touch "$RUN_ROOT/TACO_FACTORIAL_COMPLETE"
echo "[$(date -Is)] conditional TACO factorial complete"
