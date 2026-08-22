#!/usr/bin/env bash
set -Eeuo pipefail

# Matched inference-only/combined clean-tail screen. This intentionally waits
# for the focal/TTT promotion workflow to release the sole local RTX 3090.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
PILOT="${DRM_PILOT_ROOT:-$EXT/arc2026-runs/drm_w1280_perturb_focal_screen_20260813_v4}"
PROMOTIONS="${DRM_PROMOTION_ROOT:-$EXT/arc2026-runs/drm_w1280_perturb_focal_promotions_20260813_v4}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_inference_clean_tail_20260813_v1}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
STEP=1750
EVAL_BATCH=128

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY"
mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$PILOT/COMPLETE" || ! test -f "$PROMOTIONS/COMPLETE"; do
  sleep 60
done
test -s "$PILOT/summary.json"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

code_files=(
  pretrain.py evaluate_checkpoint.py
  models/inference_weight_noise_schedule.py
  models/inference_perturbations.py models/recursive_reasoning/rm.py models/layers.py
)
if ! test -s "$RUN/code.sha256"; then
  sha256sum "${code_files[@]}" >"$RUN/code.sha256"
fi
sha256sum -c "$RUN/code.sha256"
sha256sum -c "$PILOT/artifacts.sha256"

"$PY" - "$PILOT/summary.json" "$RUN/selected_checkpoints.json" "$PILOT" <<'PY'
import json, sys
from pathlib import Path
summary_path, output_path, pilot = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows=json.loads(summary_path.read_text())['rows']
key=lambda x:(x['pass@2'],x['pass@1'],x['pass@8'],x['dense_accuracy'])
control=next(x for x in rows if x['arm']=='control' and x['inference']=='clean')
perturb=max(
    (x for x in rows if x['arm'].startswith('noise_') and x['inference']=='clean'),
    key=key,
)
payload={
 'control':{'arm':'control','checkpoint':str(pilot/'control'/'checkpoints'/'step_1750'),
            'clean_row':control},
 'perturbation':{'arm':perturb['arm'],
                 'checkpoint':str(pilot/perturb['arm']/'checkpoints'/'step_1750'),
                 'clean_row':perturb},
 'selection_order':['pass@2','pass@1','pass@8','dense_accuracy'],
}
output_path.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY

mapfile -t checkpoints < <("$PY" - "$RUN/selected_checkpoints.json" <<'PY'
import json,math,sys
x=json.load(open(sys.argv[1]))
for family in ('control','perturbation'):
 item=x[family]; print('\t'.join((family,item['arm'],item['checkpoint'])))
PY
)

verify_code() { sha256sum -c "$RUN/code.sha256" >/dev/null; }

eval_one() {
  local family="$1" arm="$2" checkpoint="$3" schedule="$4" airv="$5" seed="$6"
  local hold=0 anneal=0 out="$RUN/seed$seed/$family/$arm/$schedule/airv$airv"
  local pass_ks schedule_args=()
  case "$schedule" in
    clean) ;;
    early_half) hold=6; anneal=2 ;;
    early_quarter) hold=2; anneal=2 ;;
    *) echo "unknown schedule: $schedule" >&2; return 2 ;;
  esac
  case "$airv" in
    8) pass_ks='[1,2,5,8]' ;;
    32) pass_ks='[1,2,5,8,16,32]' ;;
    128) pass_ks='[1,2,5,8,16,32,64,128]' ;;
    *) return 2 ;;
  esac
  test -s "$out/step_$STEP/metrics.json" && return
  verify_code
  test -s "$checkpoint"
  mkdir -p "$out"
  if test "$schedule" != clean; then
    schedule_args=(
      +eval_drm_recurrent_weight_noise_relative_std=0.001
      +eval_drm_recurrent_weight_noise_seed="$seed"
      +eval_drm_recurrent_weight_noise_scope=all
      +eval_drm_recurrent_weight_noise_hold_calls="$hold"
      +eval_drm_recurrent_weight_noise_anneal_calls="$anneal"
    )
  fi
  echo "[$(date -Is)] family=$family arm=$arm schedule=$schedule airv=$airv seed=$seed"
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
    --step "$STEP" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$SUITES/aug$airv]" "data_paths_test=[$SUITES/aug$airv]" \
    eval_seed="$seed" "evaluators.0.pass_Ks=$pass_ks" "${schedule_args[@]}"
}

# Seed-20260803 causal screen. Re-evaluate ordinary clean inference for both
# checkpoints at the same seed as the temporal schedules. Pilot seed-0 clean
# and fixed-noise rows remain historical context, not causal baselines here.
for spec in "${checkpoints[@]}"; do
  IFS=$'\t' read -r family arm checkpoint <<<"$spec"
  eval_one "$family" "$arm" "$checkpoint" clean 8 20260803
  eval_one "$family" "$arm" "$checkpoint" early_half 8 20260803
  eval_one "$family" "$arm" "$checkpoint" early_quarter 8 20260803
done

"$PY" - "$RUN" "$PILOT/summary.json" "$RUN/selected_checkpoints.json" <<'PY'
import json,sys
from pathlib import Path
run,pilot_path,selected_path=map(Path,sys.argv[1:])
pilot=json.loads(pilot_path.read_text())
selected=json.loads(selected_path.read_text())
rows=[]
for row in pilot['rows']:
 if row['arm'] in {'control',selected['perturbation']['arm']}:
  rows.append({**row,'source':'pilot_fixed_or_clean','seed':0})
for family in ('control','perturbation'):
 arm=selected[family]['arm']
 for schedule in ('clean','early_half','early_quarter'):
  p=run/'seed20260803'/family/arm/schedule/'airv8'/'step_1750'/'metrics.json'
  result=json.loads(p.read_text()); m=result['metrics']; b=result.get('benchmark',{})
  rows.append({'family':family,'arm':arm,'inference':schedule,'seed':20260803,
   'pass@1':m['ARC/pass@1'],'pass@2':m['ARC/pass@2'],'pass@8':m['ARC/pass@8'],
   'dense_accuracy':m['all']['accuracy'],'lm_loss':m['all']['lm_loss'],
   'evaluation_seconds':b.get('evaluation_seconds'),
   'peak_allocated_gib':b.get('cuda_peak_allocated_gib'),
   'peak_reserved_gib':b.get('cuda_peak_reserved_gib'),'metrics_path':str(p)})
key=lambda x:(x['pass@2'],x['pass@1'],x['pass@8'],x['dense_accuracy'])
control=next(
 x for x in rows
 if x.get('family')=='control' and x['arm']=='control'
 and x['inference']=='clean' and x['seed']==20260803
)
candidates=[x for x in rows if x['inference'] in {'early_half','early_quarter'}]
winner=max(candidates,key=key)
payload={'status':'screen_complete','control':control,'rows':rows,'winner':winner,
 'promote':winner['pass@2']>=control['pass@2'] and key(winner)>key(control),
 'selection_order':['pass@2','pass@1','pass@8','dense_accuracy']}
(run/'screen_summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY

mapfile -t winner < <("$PY" - "$RUN/screen_summary.json" "$RUN/selected_checkpoints.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); c=json.load(open(sys.argv[2]))
if s['promote']:
 w=s['winner']; item=c[w['family']]
 print('\t'.join((w['family'],w['arm'],item['checkpoint'],w['inference'])))
PY
)

if ((${#winner[@]} > 0)); then
  IFS=$'\t' read -r family arm checkpoint schedule <<<"${winner[0]}"
  # Deeper matched confirmation plus a second inference seed with its own
  # clean baseline. This is required before any GH200 promotion is considered.
  eval_one "$family" "$arm" "$checkpoint" "$schedule" 32 20260803
  eval_one "$family" "$arm" "$checkpoint" "$schedule" 128 20260803
  eval_one "$family" "$arm" "$checkpoint" clean 8 20260804
  eval_one "$family" "$arm" "$checkpoint" "$schedule" 8 20260804
fi

"$PY" - "$RUN" <<'PY'
import json,math,sys
from pathlib import Path
run=Path(sys.argv[1]); screen=json.loads((run/'screen_summary.json').read_text())
extra=[]
for path in run.glob('seed*/*/*/*/airv*/step_1750/metrics.json'):
 result=json.loads(path.read_text()); m=result['metrics']; b=result.get('benchmark',{})
 extra.append({'path':str(path),'pass@1':m['ARC/pass@1'],'pass@2':m['ARC/pass@2'],
  'pass@max':max(v for k,v in m.items() if k.startswith('ARC/pass@')),
  'dense_accuracy':m['all']['accuracy'],'lm_loss':m['all']['lm_loss'],
  'evaluation_seconds':b.get('evaluation_seconds'),
  'peak_allocated_gib':b.get('cuda_peak_allocated_gib'),
  'peak_reserved_gib':b.get('cuda_peak_reserved_gib'),
  'schedule':b.get('scheduled_recurrent_weight_noise')})
replication=None
l4_compatible=bool(extra) and all(
 isinstance(row['peak_reserved_gib'], (int, float))
 and math.isfinite(row['peak_reserved_gib'])
 and 0.0 <= row['peak_reserved_gib'] < 20.0
 for row in extra
)
if screen['promote']:
 winner=screen['winner']; family=winner['family']; arm=winner['arm']; schedule=winner['inference']
 def read(mode):
  path=run/'seed20260804'/family/arm/mode/'airv8'/'step_1750'/'metrics.json'
  result=json.loads(path.read_text()); m=result['metrics']
  return {'path':str(path),'pass@1':m['ARC/pass@1'],'pass@2':m['ARC/pass@2'],
          'pass@8':m['ARC/pass@8'],'dense_accuracy':m['all']['accuracy']}
 control, treatment=read('clean'),read(schedule)
 key=lambda x:(x['pass@2'],x['pass@1'],x['pass@8'],x['dense_accuracy'])
 replication={'seed':20260804,'control':control,'treatment':treatment,
  'passes_gate':treatment['pass@2']>=control['pass@2'] and key(treatment)>key(control)}
gh200_eligible=bool(
 screen['promote'] and replication and replication['passes_gate'] and l4_compatible
)
payload={'status':'complete','screen':screen,'confirmations':extra,
 'replication':replication,'l4_independent_process_memory_gate':{
  'reserved_gib_limit':20.0,'passes':l4_compatible},
 'gh200_eligible':gh200_eligible,
 'gh200_promotion':'requires_review_even_when_eligible'}
(run/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY
touch "$RUN/COMPLETE"
echo "[$(date -Is)] inference clean-tail screen complete"
