#!/bin/bash
# moeprune J6b (2026-10-22): CONTINUATION of the memory-hole RL to 40 steps (resumes from adapter_step20; the 20-step
# eval gave W2048 17.9 -> 25.4 %, full 40.4 %). Original J6 header follows.
# moeprune J6 (2026-10-20): RL under the memory hole (rl_memhole.py) on the best router-recovered pruned model.
# W and the model are picked from J5 by pick_rl_setup.py. vLLM server (R-SWA variant, mask + routers, sleep mode, dev
# endpoints, weight-sync extension) + HF trainer container on the same GPU. 20 steps x 32 tasks x 8 samples, 16k cap.
# ~15 min/step. Preemptible and resumable (adapter checkpoints every 5 steps).
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
EV=$MP/runs/eval_20261020; [ -s $EV/DONE ] || { echo "J5 not done"; exit 1; }
NAME=rl_memhole_20261020; OUT=$MP/runs/$NAME; RUNTAG=rl_memhole_cont40_20261022; mkdir -p $OUT
[ -s $OUT/setup.sh ] || python3 $SRC/moeprune/pick_rl_setup.py $EV $MP/runs/router_kd_20261020 $MP/runs/capture_20261020 \
  $MP/runs/base_gen_20261020/calib.jsonl $OUT/rl_tasks.json > $OUT/setup.sh || exit 1
source $OUT/setup.sh; cat $OUT/setup.sh
[ -d $MP/models/q36-rswa$W ] || python3 $SRC/lab/make_rswa_variant.py $W --base $BASE --dst $MP/models/q36-rswa$W
sched "START moeprune $RUNTAG (RL steps 21-40 under R-SWA W=$W on $(basename $KDDIR), ~10 h, preemptible/resumable; containers memhole-moeprune + memhole-moeprune-hf)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching --enable-sleep-mode --worker-extension-cls moeprune.vllm_ext.ArcWeightSync"
SEQS=256 GPU_UTIL=0.90 serve $MP/models/q36-rswa$W q36 $OUT -e ARC_RSWA_HEAD=0 -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src \
  -e ARC_MOE_MASK=$KDDIR/mask.json -e ARC_MOE_ROUTER=$KDDIR/routers.safetensors || { sched "FAIL moeprune $NAME (serve)"; exit 1; }
curl -sf -X POST "http://127.0.0.1:$PORT/sleep?level=1" && echo slept
# fla backward parity (q58g5): if fla's router gradients disagree with the torch reference (worst layer cos < 0.95), train
# on the exact torch DeltaNet (slower: 12 more steps instead of 20)
STEPS=40; PJ=$MP/runs/fla_parity_20261022/default.json
if [ -s $PJ ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$PJ'))['worst_layer_cos'] < 0.95 else 1)"; then
  export HFJOB_ENV="-e ARC_GDN_TORCH=1"; STEPS=32; echo "fla parity failed: torch DeltaNet, steps $STEPS" >> $OUT/cont40.log
fi
hfjob $NAME $OUT/rl_$(date +%H%M).log /src/moeprune/rl_memhole.py --model $BASE --mask $KDDIR/mask.json --routers $KDDIR/routers.safetensors \
  --server http://127.0.0.1:$PORT --challenges $PANELS/calib_challenges.json --solutions $PANELS/calib_solutions.json \
  --tasks $OUT/rl_tasks.json --out $OUT --W $W --steps $STEPS --tasks-per-step 32 --n 8 --max-tokens 16384 --lr 1e-5; rc=$?
stop_server $OUT
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune $RUNTAG rc=$rc"
