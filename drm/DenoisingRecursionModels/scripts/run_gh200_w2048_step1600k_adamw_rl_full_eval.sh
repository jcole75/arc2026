#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="${DRM_PRIOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc2_holdout30_aug0_seed626262}"
FULL_SUITES="${DRM_FULL_SUITES:-$BASE/data}"
CONFIG_HOLDOUT="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
CONFIG_FULL="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval"
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(25 50 75 100 125 150 175 200)

mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms/adamw" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PRIOR_RUN/RL_IMPROVEMENT_COMPLETE"; do
  echo "[$(date -Is)] waiting for prior RL final comparisons"
  sleep 30
done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" group="$4"
  test -f "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$group" <<'PY_VALIDATE'
import json, math, sys
p=json.load(open(sys.argv[1])); assert p['checkpoint'] == sys.argv[2]
assert int(p['step']) == int(sys.argv[3]); m=p['metrics']; group=sys.argv[4]
for k in (1,2,5,10): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" config="$4" data="$5" group="$6" views="$7"
  local out="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$group"; then
    echo "[$(date -Is)] reusing $label AIRV-$views step=$step"
    return
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$group"
}

if ! test -f "$RUN_ROOT/arms/adamw/RL_TRAIN_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE="${WANDB_MODE:-online}" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arms/adamw" \
      --run-name drm_w2048_ttt5k_rl_adamw_g4_v2_b8_s200_seed820081 \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 1e-3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 25 --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed 820081 --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  touch "$RUN_ROOT/arms/adamw/RL_TRAIN_COMPLETE"
fi

for step in "${MILESTONES[@]}"; do
  evaluate_one adamw_holdout "$RUN_ROOT/arms/adamw/step_$step" "$step" \
    "$CONFIG_HOLDOUT" "$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites/aug32" \
    arc2_holdout30 32
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SELECT'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); prior=Path(sys.argv[2]); rows=[]
for p in sorted((root/'evals/adamw_holdout/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'adamw','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
adamw=max(rows,key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
atan2=json.loads((prior/'winner.json').read_text())
control=json.loads((prior/'airv32_summary.json').read_text())['control']
overall=max([adamw,atan2],key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
summary={'selection_protocol':'fixed holdout30 AIRV32 random; pass@2, pass@1, pass@5, pass@10, cell',
         'control':control,'adamw_rows':rows,'adamw_winner':adamw,'adam_atan2_winner':atan2,
         'overall_winner':overall}
(root/'optimizer_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(overall,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

while ! test -f "$FULL_SUITES/arc15_hard100_arc2_full120_SUITES_COMPLETE"; do
  echo "[$(date -Is)] waiting for fixed full benchmark suites"
  sleep 30
done

eval "$("$PY" - "$RUN_ROOT/winner.json" "$PRIOR_RUN/winner.json" <<'PY_WINNERS'
import json,shlex,sys
overall=json.load(open(sys.argv[1])); atan2=json.load(open(sys.argv[2]))
for key,value in [('OVERALL_CHECKPOINT',overall['checkpoint']),('OVERALL_STEP',overall['rl_step']),
                  ('OVERALL_ARM',overall['arm']),('ATAN2_CHECKPOINT',atan2['checkpoint']),
                  ('ATAN2_STEP',atan2['rl_step'])]: print(key+'='+shlex.quote(str(value)))
PY_WINNERS
)"

FULL32="$FULL_SUITES/arc15_hard100_arc2_full120_aug32_seed20260808"
evaluate_one full_control "$SOURCE_CHECKPOINT" 5000 "$CONFIG_FULL" "$FULL32" arc2_full120 32
evaluate_one full_atan2 "$ATAN2_CHECKPOINT" "$ATAN2_STEP" "$CONFIG_FULL" "$FULL32" arc2_full120 32
if test "$OVERALL_CHECKPOINT" != "$ATAN2_CHECKPOINT"; then
  evaluate_one full_overall "$OVERALL_CHECKPOINT" "$OVERALL_STEP" "$CONFIG_FULL" "$FULL32" arc2_full120 32
fi

"$PY" - "$RUN_ROOT" <<'PY_FULL'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/'evals').glob('full_*/airv32/step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']
    row={'label':p.parts[-4].removeprefix('full_'),'checkpoint':x['checkpoint'],'step':x['step']}
    for group in ('arc15_hard100','arc2_full120'):
        row[group]={f'pass@{k}':m[f'ARC/{group}/pass@{k}'] for k in (1,2,5,10,32)}
    row['cell_accuracy']=m['all']['accuracy']; row['shape_accuracy']=m['all'].get('shape_accuracy')
    rows.append(row)
(root/'full_benchmark_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY_FULL

touch "$RUN_ROOT/ADAMW_RL_FULL_EVAL_COMPLETE"
echo "[$(date -Is)] AdamW RL and full benchmark complete"
