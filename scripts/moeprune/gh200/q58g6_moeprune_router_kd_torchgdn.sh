#!/bin/bash
# moeprune (2026-10-22): end-to-end router KD with the Gated-DeltaNet on the fp32 torch reference (ARC_GDN_TORCH=1)
# instead of fla, same settings as the fla fp32 lr 2e-5 run (uniform REAP 50 %, 150 steps, held-out KL every 25; fla
# floor 0.00592 @75). Tests ARC-3's hypothesis that fla's backward caps the ~0.0059 floor. KL only. ~1 h (torch DeltaNet
# is slower). Resumable (skips when routers exist).
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; D=$K/uniform_reap_0.5_fp32_lr2e-5_torchgdn; mkdir -p $D
sched "START moeprune router_kd_torchgdn_20261022 (router KD with the torch DeltaNet backward, KL only, ~1 h, preemptible)"
rc=0
if [ ! -s $D/routers.safetensors ]; then
  HFJOB_ENV="-e ARC_GDN_TORCH=1" hfjob router_torchgdn $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C \
    --mask $C/masks/uniform_reap_0.5.json --traces $MP/runs/base_gen_20261020/calib.jsonl \
    --challenges $PANELS/calib_challenges.json --out $D --steps 150 --tokens-per-step 32768 --eval-every 25 --lr 2e-5 --warmup 10; rc=$?
fi
sched "FINISH moeprune router_kd_torchgdn_20261022 rc=$rc"
