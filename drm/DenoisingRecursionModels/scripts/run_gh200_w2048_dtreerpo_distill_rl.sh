#!/usr/bin/env bash
set -euo pipefail

# Conditional d-TreeRPO self-distillation follow-up.  It runs only after the
# complete serialized queue and only when bottom-up tree credit beats its
# terminal-return tree control without falling below the untouched source.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dtreerpo_distill_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
TREE_RUN="${DRM_TREE_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_tree_tmpo_rl_20260809}"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_wd1_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_dtreerpo_distill_20260810}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=100
PROMPT_BATCH=8
RL_LR=1e-6
RL_SEED=820083
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(25 50 75 100)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/diagnostics" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/WD1_COMPLETE"; do
  echo "[$(date -Is)] waiting for final serialized wd1 predecessor"
  sleep 60
done
test -f "$TREE_RUN/TREE_TMPO_RL_COMPLETE"

if ! test -f "$RUN_ROOT/DTREERPO_DISTILL_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'tree_positive_advantage_distillation or tree_replay_adds_late'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_dtreerpo_distill_rl.sh
  touch "$RUN_ROOT/DTREERPO_DISTILL_PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/gate.json"; then
  "$PY" - "$TREE_RUN/airv32_summary.json" "$RUN_ROOT/gate.json" <<'PY_GATE'
import json,sys
from pathlib import Path
s=json.load(open(sys.argv[1]))
def key(r):
    return tuple(float(r[f'pass@{k}']) for k in (32,2,1,5,10))+(float(r['cell_accuracy']),)
bottom=s['arm_winners']['bottom_up']; terminal=s['arm_winners']['terminal']
control=max((r for r in s['rows'] if r['arm']=='control'),key=key)
run=key(bottom)>key(terminal) and key(bottom)>=key(control)
out={'run':run,'criterion':'bottom_up > terminal and bottom_up >= control under pmax,p2,p1,p5,p10,cell',
     'bottom_up':bottom,'terminal':terminal,'control':control}
Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
PY_GATE
fi

if ! "$PY" - "$RUN_ROOT/gate.json" <<'PY_RUN'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1]))['run'] else 1)
PY_RUN
then
  touch "$RUN_ROOT/DTREERPO_DISTILL_SKIPPED"
  echo "[$(date -Is)] d-TreeRPO distillation skipped by prespecified tree gate"
  exit 0
fi

eval "$("$PY" - "$TREE_RUN/source_selection.json" <<'PY_SOURCE'
import json,shlex,sys
from pathlib import Path
s=json.load(open(sys.argv[1])); w=s['winner']; ckpt=w['checkpoint']
print('SOURCE_CHECKPOINT='+shlex.quote(ckpt))
print('SOURCE_STEP='+shlex.quote(str(w['step'])))
print('SOURCE_CONFIG='+shlex.quote(str(Path(ckpt).parent/'all_config.yaml')))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
official_paper=https://arxiv.org/abs/2512.09675
official_code=https://github.com/THU-BPM/d-TreeRPO
official_code_commit=3eb6f215184bd078e948651539ce046133a68174
protocol=matched bottom-up tree RL plus late-rising positive-sibling categorical self-distillation
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')
source_ttt_step=$SOURCE_STEP
tree_baseline_summary=$TREE_RUN/airv32_summary.json
tree_branch_indices=12 15
tree_branching_factor=2
tree_leaves=4
self_distill_lambda_max=0.003
self_distill_gamma=2.0
self_distill_tau_max=2.0
self_distill_tau_beta=0.7
self_distill_active_cells=parent masked and child newly unmasked
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_seed=$RL_SEED
selection=AIRV32 pass@max then pass@2 pass@1 pass@5 pass@10 cell
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

validate_checkpoint() {
  local step="$1" checkpoint="$RUN_ROOT/arms/bottom_up_distill/step_$1"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/bottom_up_distill/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source and m['tree_objective']=='bottom_up'
assert m['tree_branch_indices']==[12,15] and int(m['tree_branching_factor'])==2
assert float(m['tree_self_distill_lambda_max'])==3e-3
assert float(m['tree_self_distill_gamma'])==2.0
assert float(m['tree_self_distill_tau_max'])==2.0
assert float(m['tree_self_distill_tau_beta'])==0.7
assert 'd-TreeRPO-inspired' in m['algorithm']
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==int(step) and int(p['total_steps'])==100
PY_VALIDATE
}

out="$RUN_ROOT/arms/bottom_up_distill"
if ! validate_checkpoint 100 2>/dev/null; then
  test ! -e "$out/rl_run.json" || { echo "refusing incomplete d-TreeRPO arm" >&2; exit 1; }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_bottom_up_distill" \
      --steps 100 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 1 --token-objective reinforce \
      --tree-objective bottom_up --tree-branch-indices 12 15 \
      --tree-branching-factor 2 --tree-self-distill-lambda-max 0.003 \
      --tree-self-distill-gamma 2 --tree-self-distill-tau-max 2 \
      --tree-self-distill-tau-beta 0.7 --policy-epochs 1 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --entropy-coef 0 --token-temperature 0.9 --position-temperature 0.5 \
      --checkpoint-interval 25 --checkpoint-keep 4 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
fi
for step in "${MILESTONES[@]}"; do validate_checkpoint "$step"; done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); g='ARC/arc2_holdout30'
for k in (1,2,5,10,views): assert math.isfinite(float(x['metrics'][f'{g}/pass@{k}']))
assert math.isfinite(float(x['metrics']['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" views="$4"
  local out_eval="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out_eval/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out_eval"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out_eval" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

for step in "${MILESTONES[@]}"; do
  evaluate_one bottom_up_distill "$out/step_$step" "$step" 32
done

"$PY" - "$RUN_ROOT" "$TREE_RUN/airv32_summary.json" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); baseline=json.load(open(sys.argv[2]))['arm_winners']['bottom_up']
g='ARC/arc2_holdout30'; rows=[]
for p in sorted((root/'evals/bottom_up_distill/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name[5:])
    rows.append({'arm':'bottom_up_distill','rl_step':step,'checkpoint':x['checkpoint'],
      **{f'pass@{k}':float(m[f'{g}/pass@{k}']) for k in (1,2,5,10,32)},
      'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (32,2,1,5,10))+(r['cell_accuracy'],)
winner=max(rows,key=key)
summary={'selection':'pmax,p2,p1,p5,p10,cell','matched_bottom_up_baseline':baseline,
         'rows':rows,'winner':winner,'improves_bottom_up':key(winner)>key(baseline)}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
PY_SUMMARY

eval "$("$PY" - "$RUN_ROOT/winner.json" <<'PY_WINNER'
import json,shlex,sys
w=json.load(open(sys.argv[1]))
print('WIN_STEP='+shlex.quote(str(w['rl_step'])))
print('WIN_CHECKPOINT='+shlex.quote(w['checkpoint']))
PY_WINNER
)"
evaluate_one bottom_up_distill "$WIN_CHECKPOINT" "$WIN_STEP" 128
eval "$("$PY" - "$TREE_RUN/airv32_summary.json" <<'PY_BASE'
import json,shlex,sys
w=json.load(open(sys.argv[1]))['arm_winners']['bottom_up']
print('BASE_STEP='+shlex.quote(str(w['rl_step'])))
PY_BASE
)"
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$TREE_RUN/evals/random_bottom_up/airv128/step_$BASE_STEP/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$RUN_ROOT/evals/bottom_up_distill/airv128/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN_ROOT/diagnostics/bottom_up_vs_distill_airv128.json"

touch "$RUN_ROOT/DTREERPO_DISTILL_COMPLETE"
echo "[$(date -Is)] d-TreeRPO positive-sibling distillation complete"
