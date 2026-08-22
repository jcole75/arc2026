#!/usr/bin/env bash
set -Eeuo pipefail

# Wait for the 56k-example rejection screen, then spend full TTT compute only
# on the selected perturbation/focal representatives.  Seed 1 always includes
# a newly trained clean control, so replication never compares mismatched
# augmentation trajectories.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
PILOT="${DRM_PILOT_ROOT:-$EXT/arc2026-runs/drm_w1280_perturb_focal_screen_20260813_v4}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_perturb_focal_promotions_20260813_v4}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
STEPS=3500
BATCH=32
EVAL_BATCH=128

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -d "$TRAIN_DATA"
mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
while ! test -f "$PILOT/COMPLETE"; do sleep 60; done
test -s "$PILOT/summary.json"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -s "$PILOT/code.sha256"
sha256sum -c "$PILOT/code.sha256"

verify_code() {
  sha256sum -c "$PILOT/code.sha256" >/dev/null
}

"$PY" scripts/select_perturb_focal_screen.py \
  "$PILOT/summary.json" "$RUN/pilot_selection.json"

mapfile -t promoted < <("$PY" - "$RUN/pilot_selection.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
seen=set()
for family in ("perturbation","focal"):
    item=x["families"][family]
    if not item["promote"]:
        continue
    row=item["winner"]
    key=(row["arm"],row["inference"])
    if key not in seen:
        seen.add(key); print("\t".join(key))
PY
)

if ((${#promoted[@]} == 0)); then
  echo "[$(date -Is)] no pilot arm passed the promotion gate"
  "$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]); (r/'summary.json').write_text(json.dumps({
 'status':'complete','outcome':'no pilot treatment promoted',
 'selection_path':str(r/'pilot_selection.json')},indent=2)+'\n')
PY
  touch "$RUN/COMPLETE"
  exit 0
fi

arm_overrides() {
  case "$1" in
    control) ;;
    noise_half) echo '++arch.training_recurrent_weight_noise_relative_std=0.001 ++arch.training_recurrent_weight_noise_warmup_steps=100 ++arch.training_recurrent_weight_noise_anneal_start_step=100 ++arch.training_recurrent_weight_noise_anneal_end_step=1750' ;;
    noise_three_quarter) echo '++arch.training_recurrent_weight_noise_relative_std=0.001 ++arch.training_recurrent_weight_noise_warmup_steps=100 ++arch.training_recurrent_weight_noise_anneal_start_step=100 ++arch.training_recurrent_weight_noise_anneal_end_step=2625' ;;
    noise_cycle1) echo '++arch.training_recurrent_weight_noise_relative_std=0.001 ++arch.training_recurrent_weight_noise_warmup_steps=100 ++arch.training_recurrent_weight_noise_noisy_think_cycles=1' ;;
    noise_cycle2) echo '++arch.training_recurrent_weight_noise_relative_std=0.001 ++arch.training_recurrent_weight_noise_warmup_steps=100 ++arch.training_recurrent_weight_noise_noisy_think_cycles=2' ;;
    focal_full) echo '++arch.focal_loss_gamma=2.0 ++arch.focal_loss_start_step=0 ++arch.focal_loss_ramp_steps=0' ;;
    focal1_final_quarter) echo '++arch.focal_loss_gamma=1.0 ++arch.focal_loss_start_step=2625 ++arch.focal_loss_ramp_steps=250' ;;
    focal2_final_quarter) echo '++arch.focal_loss_gamma=2.0 ++arch.focal_loss_start_step=2625 ++arch.focal_loss_ramp_steps=250' ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}

train_arm() {
  local seed="$1" arm="$2"
  local out="$RUN/seed$seed/$arm/checkpoints"
  verify_code
  test -s "$out/step_$STEPS" && return
  mkdir -p "$out"
  read -r -a overrides <<<"$(arm_overrides "$arm")"
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
    --output-dir "$out" --adapt-epochs "$STEPS" --max-steps "$STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
    --ema-snapshot-steps "$STEPS" --ema-rate 0.999 --wandb-mode disabled \
    global_batch_size="$BATCH" seed="$seed" optimizer=adam_atan2 lr=6e-5 \
    lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
    "${overrides[@]}"
}

checkpoint_for() {
  local seed="$1" arm="$2"
  echo "$RUN/seed$seed/$arm/checkpoints/step_$STEPS"
}

eval_arm() {
  local seed="$1" arm="$2" mode="$3" airv="$4"
  local checkpoint out pass_ks noise_args=()
  verify_code
  checkpoint="$(checkpoint_for "$seed" "$arm")"
  out="$RUN/seed$seed/$arm/$mode/airv$airv"
  test -s "$out/step_$STEPS/metrics.json" && return
  mkdir -p "$out"
  test "$mode" = noisy && noise_args=(--parameter-noise-relative-std 0.001 --parameter-noise-seed 20260803)
  case "$airv" in
    8) pass_ks='[1,2,5,8]' ;;
    32) pass_ks='[1,2,5,8,16,32]' ;;
    128) pass_ks='[1,2,5,8,16,32,64,128]' ;;
    *) return 2 ;;
  esac
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
    --step "$STEPS" "${noise_args[@]}" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$SUITES/aug$airv]" "data_paths_test=[$SUITES/aug$airv]" \
    eval_seed=20260803 "evaluators.0.pass_Ks=$pass_ks"
}

# Full-dose seed-0 confirmation always trains a fresh clean control in this
# workflow.  A historical run with nominally identical settings did not
# reproduce the current control trace exactly, so reusing it would weaken the
# causal comparison against treatments trained under the frozen source.
train_arm 0 control
eval_arm 0 control clean 8

# Train the pilot representatives. Always retain a clean readout so a combined
# TTT+inference winner remains causally legible.
for item in "${promoted[@]}"; do
  IFS=$'\t' read -r arm mode <<<"$item"
  train_arm 0 "$arm"
  eval_arm 0 "$arm" clean 8
  test "$mode" = clean || eval_arm 0 "$arm" "$mode" 8
done

"$PY" - "$RUN" "$STEPS" "${promoted[@]}" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]); steps=int(sys.argv[2]); specs=sys.argv[3:]
def row(arm,mode):
 p=run/'seed0'/arm/mode/'airv8'/f'step_{steps}'/'metrics.json'
 m=json.load(open(p))['metrics']
 return {'arm':arm,'inference':mode,'pass@1':m['ARC/pass@1'],
         'pass@2':m['ARC/pass@2'],'pass@8':m['ARC/pass@8'],
         'dense_accuracy':m['all']['accuracy'],'metrics_path':str(p)}
rows=[row('control','clean')]
for spec in specs:
 arm,mode=spec.split('\t'); rows.append(row(arm,'clean'))
 if mode!='clean': rows.append(row(arm,mode))
control=rows[0]
key=lambda x:(x['pass@2'],x['pass@1'],x['pass@8'],x['dense_accuracy'])
winners=[]
for prefix in ('noise_','focal'):
 candidates=[x for x in rows[1:] if x['arm'].startswith(prefix)]
 # Inference-only control belongs to perturbation when selected by the pilot.
 if prefix=='noise_': candidates += [x for x in rows[1:] if x['arm']=='control']
 if candidates:
  winner=max(candidates,key=key)
  winners.append({'family':'perturbation' if prefix=='noise_' else 'focal',
                  'winner':winner,'promote':winner['pass@2']>=control['pass@2'] and key(winner)>key(control)})
payload={'status':'complete','control':control,'rows':rows,'families':winners}
(run/'full_seed0_selection.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY

mapfile -t confirmed < <("$PY" - "$RUN/full_seed0_selection.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); seen=set()
for item in x['families']:
 if item['promote']:
  r=item['winner']; key=(r['arm'],r['inference'])
  if key not in seen: seen.add(key); print('\t'.join(key))
PY
)

for item in "${confirmed[@]}"; do
  IFS=$'\t' read -r arm mode <<<"$item"
  eval_arm 0 "$arm" "$mode" 32
  eval_arm 0 "$arm" "$mode" 128
done

# One matched replication seed: newly train both clean control and every
# confirmed treatment, then require the same no-pass@2-regression gate.
if ((${#confirmed[@]} > 0)); then
  train_arm 1 control
  eval_arm 1 control clean 8
  for item in "${confirmed[@]}"; do
    IFS=$'\t' read -r arm mode <<<"$item"
    train_arm 1 "$arm"
    eval_arm 1 "$arm" clean 8
    test "$mode" = clean || eval_arm 1 "$arm" "$mode" 8
  done
fi

"$PY" - "$RUN" "$STEPS" "${confirmed[@]}" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]); steps=int(sys.argv[2]); specs=sys.argv[3:]
def get(seed,arm,mode,airv=8):
 p=run/f'seed{seed}'/arm/mode/f'airv{airv}'/f'step_{steps}'/'metrics.json'
 if not p.is_file(): return None
 result=json.load(open(p)); m=result['metrics']; b=result.get('benchmark',{})
 return {'seed':seed,'arm':arm,'inference':mode,'airv':airv,
  'pass@1':m['ARC/pass@1'],'pass@2':m['ARC/pass@2'],
  'pass@max':m[f'ARC/pass@{airv}'],'dense_accuracy':m['all']['accuracy'],
  'lm_loss':m['all']['lm_loss'],'evaluation_seconds':b.get('evaluation_seconds'),
  'evaluation_peak_allocated_gib':b.get('cuda_peak_allocated_gib'),
  'evaluation_peak_reserved_gib':b.get('cuda_peak_reserved_gib'),
  'metrics_path':str(p)}
rows=[]
for seed in (0,1):
 for arm,mode in [('control','clean')]+[tuple(x.split('\t')) for x in specs]:
  for selected_mode in dict.fromkeys(('clean',mode)):
   r=get(seed,arm,selected_mode)
   if r: rows.append(r)
for arm,mode in [tuple(x.split('\t')) for x in specs]:
 for airv in (32,128):
  r=get(0,arm,mode,airv)
  if r: rows.append(r)
payload={'status':'complete','protocol':'56k pilot -> 112k seed0 -> matched 112k seed1',
 'rows':rows,'full_seed0_selection':str(run/'full_seed0_selection.json')}
(run/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY
touch "$RUN/COMPLETE"
echo "[$(date -Is)] full perturbation/focal promotion program complete"
