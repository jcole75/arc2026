#!/usr/bin/env bash
set -euo pipefail

# Checkpoint-compatible x-prediction-flow screen. A fixed label-free confidence
# policy first validates the persistent soft-state mechanism. Both the original
# raw-embedding LERP and a direction-SLERP geometry control are evaluated after
# the latter was motivated by arXiv:2608.06529 and confirmed by DRM's nearly
# constant-norm, near-orthogonal label embeddings. A learned GRPO step-size head
# is not trained unless this cheaper mechanism/alignment gate clears.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
SOURCE_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
SUITES_BASE="${DRM_SUITES_BASE:-$EXTERNAL/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_self_generated_error_ttt_20260809/SELF_GENERATED_ERROR_TTT_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_xflow_alignment_screen_20260809}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_BATCH=12
TTT_STEPS=100
EVAL_BATCH=128
EVAL_SEED=20260803

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
test -s "$SOURCE" || { echo "missing source checkpoint: $SOURCE" >&2; exit 1; }
echo "$SOURCE_SHA256  $SOURCE" | sha256sum -c -
for path in "$TRAIN_DATA/train/all__inputs.npy" \
  "$SUITES_BASE/aug8/test_puzzles.json" \
  "$SUITES_BASE/aug32/test_puzzles.json"; do
  test -s "$path" || { echo "missing dataset artifact: $path" >&2; exit 1; }
done

mkdir -p "$RUN/checkpoints" "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another x-flow launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for self-generated-error TTT screen"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_route_loop.py \
    -k 'x_prediction or xflow'
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py pretrain.py
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

adapt_arm() {
  local arm="$1"
  local weight="$2"
  local out="$RUN/checkpoints/$arm"
  local checkpoint="$out/step_$TTT_STEPS"
  if test -s "$checkpoint"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$out" --adapt-epochs "$TTT_STEPS" \
      --max-steps "$TTT_STEPS" --log-every 10 --checkpoint-every 100 \
      --recovery-keep 1 --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.99 \
      --wandb-mode disabled global_batch_size="$TTT_BATCH" \
      optimizer=adam_atan2 lr=3e-5 lr_min_ratio=0.1 lr_warmup_steps=50 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true +x_prediction_alignment_weight="$weight"
  test -s "$checkpoint"
}

adapt_arm ordinary100 0.0
adapt_arm align001 0.01
adapt_arm align010 0.10
adapt_arm align100 1.0

evaluate_one() {
  local views="$1" arm="$2" checkpoint="$3" checkpoint_step="$4"
  local decoder="$5" inference_steps="$6"
  local xflow=false interpolation=linear
  case "$decoder" in
    random) ;;
    xflow_linear) xflow=true ;;
    xflow_spherical) xflow=true; interpolation=spherical ;;
    *) echo "unknown x-flow decoder: $decoder" >&2; return 1 ;;
  esac
  local suite="$SUITES_BASE/aug$views"
  local out="$RUN/evals/airv$views/$arm/${decoder}_nfe$inference_steps"
  local metrics="$out/step_$checkpoint_step/metrics.json"
  local pass_ks="[1,2,5,$views]"
  if test "$views" -ge 10; then pass_ks="[1,2,5,10,$views]"; fi
  if test -s "$metrics"; then return; fi
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" \
      --step "$checkpoint_step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$suite]" "data_paths_test=[$suite]" \
      eval_seed="$EVAL_SEED" +eval_drm_xflow="$xflow" \
      +eval_drm_xflow_interpolation="$interpolation" \
      +eval_drm_self_conditioning_weight=0.0 \
      arch.diffusion_num_inference_steps="$inference_steps" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$pass_ks"
  test -s "$metrics"
}

for arm in source ordinary100 align001 align010 align100; do
  checkpoint="$SOURCE"; checkpoint_step=1600000
  if test "$arm" != source; then
    checkpoint="$RUN/checkpoints/$arm/step_$TTT_STEPS"
    checkpoint_step="$TTT_STEPS"
  fi
  evaluate_one 8 "$arm" "$checkpoint" "$checkpoint_step" random 16
  for nfe in 4 8 16; do
    evaluate_one 8 "$arm" "$checkpoint" "$checkpoint_step" xflow_linear "$nfe"
    evaluate_one 8 "$arm" "$checkpoint" "$checkpoint_step" xflow_spherical "$nfe"
  done
done

"$PY" - "$RUN" <<'PY_SELECT'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for path in sorted((root/'evals/airv8').glob('*/*/step_*/metrics.json')):
    x=json.loads(path.read_text()); m=x['metrics']; decoder_nfe=path.parents[1].name
    decoder,nfe=decoder_nfe.rsplit('_nfe',1)
    rows.append({'arm':path.parents[2].name,'decoder':decoder,'nfe':int(nfe),
        'checkpoint':x['checkpoint'],
        **{f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,8)},
        'cell_accuracy':float(m['all']['accuracy']),
        'shape_accuracy':float(m['all']['shape_accuracy']),
        'metrics_path':str(path)})
assert len(rows)==35, len(rows)
def rank(r): return tuple(r[k] for k in ('pass@2','pass@1','pass@5','pass@8','cell_accuracy'))
aligned=[r for r in rows if r['arm'].startswith('align') and r['decoder'].startswith('xflow_')]
winner=max(aligned,key=rank)
matched=[r for r in rows if r['arm']=='ordinary100' and r['decoder']==winner['decoder'] and r['nfe']==winner['nfe']][0]
full=[r for r in rows if r['arm']=='ordinary100' and r['decoder']=='random' and r['nfe']==16][0]
promote=rank(winner)>rank(matched)
summary={'papers':['arXiv:2606.29066','arXiv:2608.06529'],'screen_is_label_informed':True,
    'mechanism':'persistent mask-anchored x-prediction flow with fixed log-confidence policy; matched raw LERP versus direction-SLERP geometry control',
    'alignment':'ordinary support TTT plus expected-embedding clean-state MSE',
    'selection_order':['pass@2','pass@1','pass@5','pass@8','cell_accuracy'],
    'rows':rows,'winner':winner,'matched_unaligned_xflow':matched,
    'ordinary_ttt_random_nfe16':full,'promote_to_airv32':promote,
    'learned_policy_gate':'only if aligned xflow beats matched unaligned xflow'}
(root/'airv8_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SELECT

if "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["promote_to_airv32"]' "$RUN/airv8_summary.json"; then
  read -r winner_arm winner_nfe <<<"$($PY -c 'import json,sys; w=json.load(open(sys.argv[1]))["winner"]; print(w["arm"],w["nfe"])' "$RUN/airv8_summary.json")"
  winner_decoder="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["decoder"])' "$RUN/airv8_summary.json")"
  evaluate_one 32 "$winner_arm" "$RUN/checkpoints/$winner_arm/step_$TTT_STEPS" "$TTT_STEPS" "$winner_decoder" "$winner_nfe"
  evaluate_one 32 ordinary100 "$RUN/checkpoints/ordinary100/step_$TTT_STEPS" "$TTT_STEPS" "$winner_decoder" "$winner_nfe"
  evaluate_one 32 ordinary100 "$RUN/checkpoints/ordinary100/step_$TTT_STEPS" "$TTT_STEPS" random 16
fi

"$PY" - "$RUN" <<'PY_FINAL'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); screen=json.loads((root/'airv8_summary.json').read_text())
confirmation={}
for path in sorted((root/'evals/airv32').glob('*/*/step_*/metrics.json')):
    x=json.loads(path.read_text()); m=x['metrics']; decoder_nfe=path.parents[1].name
    decoder,nfe=decoder_nfe.rsplit('_nfe',1)
    confirmation[f'{path.parents[2].name}/{decoder_nfe}']={
        'arm':path.parents[2].name,'decoder':decoder,'nfe':int(nfe),
        'checkpoint':x['checkpoint'],
        **{f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,10,32)},
        'cell_accuracy':float(m['all']['accuracy']),
        'shape_accuracy':float(m['all']['shape_accuracy']),
        'metrics_path':str(path)}
def rank(r): return tuple(r[k] for k in ('pass@2','pass@1','pass@5','pass@10','cell_accuracy'))
gate=False
if screen['promote_to_airv32']:
    winner=screen['winner']; treatment=confirmation[f'{winner["arm"]}/{winner["decoder"]}_nfe{winner["nfe"]}']
    control=confirmation[f'ordinary100/{winner["decoder"]}_nfe{winner["nfe"]}']
    gate=rank(treatment)>rank(control)
summary={'airv8_screen':screen,'airv32_confirmation':confirmation,
    'policy_gate_passed':gate,
    'policy_gate':'aligned x-flow must beat update-matched unaligned x-flow at identical NFE on both AIRV-8 selection and AIRV-32 confirmation'}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
(root/('XFLOW_POLICY_GATE_PASSED' if gate else 'XFLOW_POLICY_GATE_REJECTED')).touch()
print(json.dumps(summary,indent=2,sort_keys=True))
PY_FINAL

touch "$RUN/XFLOW_ALIGNMENT_SCREEN_COMPLETE"
echo "[$(date -Is)] x-prediction-flow alignment screen complete"
