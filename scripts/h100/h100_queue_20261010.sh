#!/bin/bash
# H100 burst queue (2026-10-10 night): after bootstrap, (1) fp8-KV accuracy arm (Triton, drafter pinned), (2) W40k/K0
# second seed (Triton, bf16 KV; seed 6 via --seed-base), both eval120 attempt 1 on the Kaggle build. Results compared
# against GH200 arms (e)/(d) by the local analyzer (H100 = same Hopper numerics for NVFP4).
set -u
S=/home/ubuntu/arc2026-staged; M=/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4; SCHED=/home/ubuntu/H100_SCHEDULE.md
until grep -q BOOTSTRAP_DONE $S/bootstrap.log 2>/dev/null; do sleep 60; done
bash $S/serve_and_run_h100.sh direct_xhigh_a1_eval120_vllm030_triton_fp8kv_h100_20261010 \
  "--attention-backend TRITON_ATTN --kv-cache-dtype fp8" "-e VLLM_FORCE_ATTN_BACKEND=TRITON_ATTN" ""
# W40k/K0 variant dir (symlinks + rswa_window in config.json), seed 2
python3 $S/scripts/lab/make_rswa_variant.py 40960 --base $M --dst /home/ubuntu/models/nvfp4-rswa40960 > $S/variant40k.log 2>&1
sed -e "s#M=/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4#M=/home/ubuntu/models/nvfp4-rswa40960#" $S/serve_and_run_h100.sh > $S/serve_and_run_h100_w40k.sh
bash $S/serve_and_run_h100_w40k.sh direct_xhigh_a1_eval120_memhole_w40k_k0_seed2_h100_20261010 \
  "--attention-backend TRITON_ATTN" "" "--seed-base 6"
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FINISH queue (fp8 KV, W40k seed 2)" >> $SCHED
echo H100_QUEUE_DONE >> $S/h100_queue.log
