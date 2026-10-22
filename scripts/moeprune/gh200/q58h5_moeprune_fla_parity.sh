#!/bin/bash
# moeprune (2026-10-22): fla vs fp32-torch Gated-DeltaNet backward parity on Qwen3.6 router gradients (fla_parity.py),
# after ARC-3 found fla 0.5.2 router-gradient cosines down to 0.31 per layer on Flash-Next. Our router KD and RL used
# fla's backward (training image has fla). 3 calib traces x 8k tokens, uniform REAP 50 % mask + its KD routers; fla
# default and FLA_FLASH_QLA=0. Runs first after ARC-3's release: it decides whether the RL continuation (q58l) and the
# router KD should switch to the torch path. ~25 min.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; OUT=$MP/runs/fla_parity_20261022; mkdir -p $OUT
sched "START moeprune fla_parity_20261022 (fla vs torch DeltaNet backward, router-gradient parity, ~25 min)"
rc=0
for V in default qla0; do
  [ -s $OUT/$V.json ] && continue
  X=""; [ $V = qla0 ] && X="FLA_FLASH_QLA=0"
  sudo -n docker rm -f memhole-moeprune-hf >/dev/null 2>&1
  sudo -n docker run --rm --name memhole-moeprune-hf --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${X:+-e $X} -v $SRC:/src -v /lambda/nfs/east-3:/lambda/nfs/east-3 \
    --entrypoint python3 arc/moeprune-train:v1 /src/moeprune/fla_parity.py --model $BASE --capture $C \
    --mask $C/masks/uniform_reap_0.5.json --routers $K/uniform_reap_0.5/routers.safetensors \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --n 3 --max-len 8192 \
    --out $OUT/$V.json > $OUT/$V.log 2>&1; rc=$?
  [ $rc -eq 0 ] || break
done
sched "FINISH moeprune fla_parity_20261022 rc=$rc"
