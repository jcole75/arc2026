#!/usr/bin/env bash
set -euo pipefail

# Conditional policy-only GRPO follow-up for x-prediction flow.  It never
# updates DRM and starts only after alignment wins twice at matched NFE.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
ALIGN="${DRM_ALIGNMENT_RUN:-$EXTERNAL/arc2026-runs/drm_w2048_xflow_alignment_screen_20260809}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$ALIGN/XFLOW_ALIGNMENT_SCREEN_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_xflow_policy_grpo_20260809}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
SUITES_BASE="${DRM_SUITES_BASE:-$EXTERNAL/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=128
EVAL_SEED=20260803
MILESTONES=(25 50 75 100 125 150 175 200)

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
mkdir -p "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another x-flow policy launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for x-flow alignment screen"
  sleep 60
done

if ! test -f "$ALIGN/XFLOW_POLICY_GATE_PASSED"; then
  touch "$RUN/XFLOW_POLICY_SKIPPED" "$RUN/XFLOW_POLICY_SCREEN_COMPLETE"
  echo "[$(date -Is)] x-flow policy skipped: alignment did not clear AIRV-32 gate"
  exit 0
fi

read -r WINNER_ARM WINNER_DECODER NFE <<<"$($PY -c 'import json,sys; w=json.load(open(sys.argv[1]))["airv8_screen"]["winner"]; print(w["arm"],w["decoder"],w["nfe"])' "$ALIGN/summary.json")"
case "$WINNER_DECODER" in
  xflow_linear) INTERPOLATION=linear ;;
  xflow_spherical) INTERPOLATION=spherical ;;
  *) echo "unexpected winning x-flow decoder: $WINNER_DECODER" >&2; exit 1 ;;
esac
SOURCE_CHECKPOINT="$ALIGN/checkpoints/$WINNER_ARM/step_100"
SOURCE_CONFIG="$ALIGN/checkpoints/$WINNER_ARM/all_config.yaml"
SOURCE_SHA256="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
for path in "$PY" "$SOURCE_CHECKPOINT" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/train/all__inputs.npy" "$SUITES_BASE/aug8/test_puzzles.json"; do
  test -s "$path" || { echo "missing required x-flow artifact: $path" >&2; exit 1; }
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_DIR="$RUN/wandb"
mkdir -p "$WANDB_DIR"

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_route_loop.py \
    -k 'xflow or x_prediction'
  "$PY" -m py_compile scripts/train_drm_xflow_policy.py evaluate_checkpoint.py
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN/train/XFLOW_POLICY_TRAINING_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online \
    "$PY" -u scripts/train_drm_xflow_policy.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE_CHECKPOINT" \
      --expected-checkpoint-sha256 "$SOURCE_SHA256" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN/train" \
      --steps 200 --prompt-batch-size 4 --group-size 8 \
      --inference-steps "$NFE" --policy-hidden-size 128 \
      --learning-rate 3e-4 --policy-epochs 4 --clip-epsilon 0.2 \
      --completion-weight 0.1 --minimum-concentration 2 \
      --maximum-concentration 20 --minimum-step-fraction 0.00390625 \
      --reedit-margin 0.1 --interpolation "$INTERPOLATION" \
      --checkpoint-interval 25 --seed 826081 \
      --wandb-project ARC-2026-DRM-RL \
      --run-name drm_w2048_xflow_policy_${INTERPOLATION}_g8_nfe${NFE}_seed826081 \
      --wandb-mode online
fi

evaluate_policy() {
  local views="$1" policy_step="$2"
  local suite="$SUITES_BASE/aug$views"
  local policy="$RUN/train/policy_step_$policy_step.pt"
  local out="$RUN/evals/airv$views/policy_step_$policy_step"
  local metrics="$out/step_$policy_step/metrics.json"
  local pass_ks="[1,2,5,$views]"
  if test "$views" -ge 10; then pass_ks="[1,2,5,10,$views]"; fi
  if test -s "$metrics"; then return; fi
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --xflow-policy-checkpoint "$policy" \
      --output-dir "$out" --step "$policy_step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$suite]" \
      "data_paths_test=[$suite]" eval_seed="$EVAL_SEED" \
      +eval_drm_xflow=true +eval_drm_self_conditioning_weight=0.0 \
      +eval_drm_xflow_interpolation="$INTERPOLATION" \
      arch.diffusion_num_inference_steps="$NFE" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  test -s "$metrics"
}

for step in "${MILESTONES[@]}"; do evaluate_policy 8 "$step"; done

"$PY" - "$RUN" "$ALIGN" "$WINNER_ARM" "$WINNER_DECODER" "$NFE" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,align=map(Path,sys.argv[1:3]); arm=sys.argv[3]; decoder=sys.argv[4]; nfe=int(sys.argv[5]); rows=[]
for p in sorted((root/'evals/airv8').glob('policy_step_*/step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parents[1].name.rsplit('_',1)[1])
    rows.append({'policy_step':step,'policy_checkpoint':str(root/'train'/f'policy_step_{step}.pt'),
        **{f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,8)},
        'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':float(m['all']['shape_accuracy']),
        'metrics_path':str(p)})
def rank(r): return tuple(r[k] for k in ('pass@2','pass@1','pass@5','pass@8','cell_accuracy'))
winner=max(rows,key=rank)
fixed=json.loads((align/'summary.json').read_text())['airv8_screen']['winner']
assert fixed['arm']==arm and fixed['decoder']==decoder and int(fixed['nfe'])==nfe
promote=rank(winner)>rank(fixed)
summary={'rows':rows,'winner':winner,'fixed_xflow_control':fixed,
    'selection_order':['pass@2','pass@1','pass@5','pass@8','cell_accuracy'],
    'promote_to_airv32':promote,'drm_updates':0,'query_labels_used_for_training':False}
(root/'airv8_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SELECT

if "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["promote_to_airv32"]' "$RUN/airv8_summary.json"; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["policy_step"])' "$RUN/airv8_summary.json")"
  evaluate_policy 32 "$WINNER_STEP"
fi

"$PY" - "$RUN" "$ALIGN" "$WINNER_ARM" "$WINNER_DECODER" "$NFE" <<'PY_FINAL'
import json,sys
from pathlib import Path
root,align=map(Path,sys.argv[1:3]); arm=sys.argv[3]; decoder=sys.argv[4]; nfe=int(sys.argv[5])
screen=json.loads((root/'airv8_summary.json').read_text()); confirmation=None; passed=False
if screen['promote_to_airv32']:
    step=screen['winner']['policy_step']; p=root/'evals/airv32'/f'policy_step_{step}'/f'step_{step}'/'metrics.json'
    x=json.loads(p.read_text()); m=x['metrics']; confirmation={
        'policy_step':step,**{f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,10,32)},
        'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)}
    fixed=json.loads((align/'summary.json').read_text())['airv32_confirmation'][f'{arm}/{decoder}_nfe{nfe}']
    def rank(r): return tuple(r[k] for k in ('pass@2','pass@1','pass@5','pass@10','cell_accuracy'))
    passed=rank(confirmation)>rank(fixed)
else: fixed=None
summary={'airv8_screen':screen,'airv32_confirmation':confirmation,
    'airv32_fixed_xflow_control':fixed,'policy_confirmation_passed':passed}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
(root/('XFLOW_POLICY_CONFIRMED' if passed else 'XFLOW_POLICY_REJECTED')).touch()
print(json.dumps(summary,indent=2,sort_keys=True))
PY_FINAL

touch "$RUN/XFLOW_POLICY_SCREEN_COMPLETE"
echo "[$(date -Is)] conditional x-flow policy GRPO screen complete"
