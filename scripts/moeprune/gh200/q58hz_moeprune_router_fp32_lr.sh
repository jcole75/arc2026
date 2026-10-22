#!/bin/bash
# moeprune (2026-10-21 22:10): end-to-end router KD with fp32 master router weights (train_router.py default since 10-21;
# the bf16-stepped runs changed only 33 % of router entries, 0.0 % of those with |w| >= 0.008), uniform REAP 50 %, lr
# sweep 5e-6 / 2e-5 / 5e-5 (held-out KL every 25 steps), then the evalcand arm (FP8, seed 3, paired with J5) for the lr
# with the lowest held-out KL. Writes router_kd/lr_sweep_fp32.json and links router_kd/uniform_reap_0.5_fp32 to the
# winner. Runs before the RL eval so ARC-3's 08:00 CT pilot can use the lr. ~1.5 h. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; EV=$MP/runs/eval_20261020; MK=uniform_reap_0.5
sched "START moeprune router_fp32_lr_20261022 (fp32-master router KD lr sweep + best-lr accuracy arm, ~1.5 h, preemptible)"
rc=0
for LR in 2e-5 5e-6 5e-5; do
  D=$K/${MK}_fp32_lr$LR; mkdir -p $D; [ -s $D/routers.safetensors ] && continue
  hfjob router_fp32 $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $C/masks/$MK.json \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr $LR --warmup 10; rc=$?
  [ $rc -eq 0 ] || break
done
if [ $rc -eq 0 ]; then
  BEST=$(python3 - <<PY
import json, os
K="$K"; r={}
for lr in ("5e-6", "2e-5", "5e-5"):
    p=f"{K}/$MK"+f"_fp32_lr{lr}/best.json"
    if os.path.exists(p): r[lr]=json.load(open(p))
json.dump(r, open(f"{K}/lr_sweep_fp32.json", "w"), indent=1)
print(min(r, key=lambda k: r[k]["best_held_kl"]))
PY
)
  ln -sfn ${MK}_fp32_lr$BEST $K/${MK}_fp32; echo "best lr $BEST" >> $K/lr_sweep_fp32.log
  AO=$EV/kd_${MK}_fp32; mkdir -p $AO
  if [ ! -s $AO/DONE ] && ! claimed; then
    export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
    if serve $FP8 q36 $AO -e ARC_MOE_MASK=$K/${MK}_fp32/mask.json -e ARC_MOE_ROUTER=$K/${MK}_fp32/routers.safetensors; then
      echo "lr $BEST" > $AO/LR; gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; rc=$?; stop_server $AO; [ $rc -eq 0 ] && echo ok > $AO/DONE
    else rc=1; fi
  fi
fi
sched "FINISH moeprune router_fp32_lr_20261022 rc=$rc"
