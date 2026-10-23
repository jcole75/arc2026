#!/bin/bash
# The router-KD pilot on the GH200 in one chained job (research/router_kd_pilot_runbook.md): claim -> gate 0 -> teacher session (parity,
# teacher cache, mask KL ladder) -> KD training -> release.  Run as ubuntu inside tmux, in the ARC-3 window (08:00-16:00 CT):
#   tmux new -s arc3-routerkd 'bash /home/ubuntu/arc3-staged/router-kd/scripts/router_kd/gh200/pilot.sh pilot-YYYYMMDD'
source "$(dirname "$0")/common.sh"
TAG=${1:?run tag}
END_CT=${END_CT:-15:40}                   # everything stops here so the release line lands before 16:00 CT
OUT=$A/runs/$TAG; mkdir -p $OUT
LR=$(cat $A/pilot_lr 2>/dev/null || echo 2e-5)   # override by writing e.g. 5e-6 into $A/pilot_lr before the start (ARC-2 lr sweep, 10-22)
# optional train.py flags (unset: unchanged): MSE_WEIGHT (per-layer MSE vs the unpruned blocks, masked teacher-sized student), SAVE_EVERY
TRAIN_EXTRA="${MSE_WEIGHT:+--mse-weight $MSE_WEIGHT} ${SAVE_EVERY:+--save-every $SAVE_EVERY}"
# precondition: the pre-flight passed, including the dense source = Intel (no claim is made otherwise)
python3 -c "import json,sys; sys.exit(0 if json.load(open('$A/preflight/check_dense.json')).get('all_ok') else 1)" 2>/dev/null \
  && grep -q "PREFLIGHT OK" $A/preflight/preflight.out 2>/dev/null || { echo "pre-flight not OK: $A/preflight"; exit 7; }
# claim first (ARC-2's queue stops its job on this line and frees the lock), then take the lock
sched "CLAIMS GPU (router KD pilot $TAG: gate0, parity, teacher cache, mask ladder, train; container $NAME; until $END_CT CT)"
release() { sudo -n docker rm -f $NAME >/dev/null 2>&1; sched "RELEASE $(TZ=America/Chicago date +%F): GPU free for ARC-2 (router KD pilot $TAG: $1)"; }
trap 'release "stopped rc=$? at $(tail -1 $OUT/steps.txt 2>/dev/null)"' EXIT
exec 9>$LOCK
timeout 900 flock 9 || { echo "lock not free 15 min after the claim"; exit 8; }
for i in $(seq 60); do gpu_idle && break; sleep 10; done          # ARC-2's watcher stops within 5 min of a claim
gpu_idle || { echo "GPU still busy after 10 min"; exit 10; }
[ "$(mins_until $END_CT)" -gt 180 ] || { echo "less than 3 h left before $END_CT CT"; exit 9; }
# 1. gate 0: fla vs exact torch router gradients on 3 real windows + memory/time probes at 32k/64k/131k (~35 min)
dock gate0 $OUT --gpu scripts.router_kd.gate0 $M --kernels native --examples $DATA --out $OUT/gate0.json --windows 3 \
  --probe-lengths 32768,65536,131072 || exit 11
KERN=$(python3 -c "import json; print(json.load(open('$OUT/gate0.json'))['decision']['use'])")
WIN=$(python3 -c "
import json; p=json.load(open('$OUT/gate0.json')).get('probes', [])
ok=[x for x in p if x['profile']=='$KERN' and 'oom' not in x and x['length']==131072 and (x['peak_gib'] or 0) < 88]
print(8192 if ok else 4096)")
echo "$(ct) kernels=$KERN max_window=$WIN" >> $OUT/steps.txt
# 2. teacher session (~75-95 min): parity (stop on FAIL), teacher top-64 cache (held, then train with a budget), mask ladder (30-45 min)
TB=$(( $(mins_until $END_CT) - 160 )); [ $TB -lt 15 ] && TB=15
dock teacher $OUT --gpu scripts.router_kd.teacher_session $M --kernels $KERN --examples $DATA --teacher $TEACHER --out-dir $OUT \
  --parity-items $A/parity/servedloss_items.json --parity-ref $A/parity/lora_servedloss.json --teacher-budget-min $TB || exit 12
MASK=$(python3 -c "
import json; r=json.load(open('$OUT/ladder.json')); print(r['masks'][r['pick']['pilot_mask']]['path'])")
echo "$(ct) pilot mask $MASK lr $LR" >> $OUT/steps.txt
# 3. KD training (~1.2-2.3 h) with the remaining time as its budget
dock train $OUT --gpu scripts.router_kd.train $M --kernels $KERN --examples $DATA --teacher $TEACHER --mask $MASK --out $OUT/train --lr $LR \
  --max-window $WIN --budget-min $(( $(mins_until $END_CT) - 12 )) $TRAIN_EXTRA || exit 13
# 4. optional second arm (routine deep_dive_20261021_router_kd_expected_gain P1): KD on the REAP-50 mask from the same teacher cache, if
#    >= 75 min remain; its measured per-action gap (0.86 at R=18) makes a recovery readable in play, unlike the base mask's silent zone
R50=/src/configs/flashnext/prune50reap_arc3_capture_20261021.json   # container path (the repo subset is mounted at /src)
SECOND=""
if [ "$(basename "$MASK")" != "$(basename $R50)" ] && [ "$(mins_until $END_CT)" -ge 75 ]; then
  dock train_reap50 $OUT --gpu scripts.router_kd.train $M --kernels $KERN --examples $DATA --teacher $TEACHER --mask $R50 --out $OUT/train-reap50 --lr $LR \
    --max-window $WIN --budget-min $(( $(mins_until $END_CT) - 12 )) $TRAIN_EXTRA \
    && SECOND="; reap50 arm: $(python3 -c "import json; s=json.load(open('$OUT/train-reap50/summary.json')); print('held KL %.5f -> %.5f at step %d' % (s['held_kl_before'], s['held_kl_best'], s['best_step']))")"
fi
trap - EXIT
release "done; $(python3 -c "import json; s=json.load(open('$OUT/train/summary.json')); print('held KL %.5f -> %.5f at step %d, stop %s' % (s['held_kl_before'], s['held_kl_best'], s['best_step'], s['stop']))")$SECOND"
