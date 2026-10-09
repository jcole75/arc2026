#!/bin/bash
# v3 (2026-10-09 01:35 CT): replaces queue2 after arm (d). Arm (e) (0.30 default backend, full attention) matched 0.29
# (61/172, token ratio 1.010), so arm (a)'s 1.4-1.5x lengthening is the memory-hole path. Lab suggestion: R-SWA kernel
# math may differ from full attention even when nothing is hidden. Before spending ~10 h on W24k/W40k arms, an
# exactness gate (scripts/memhole/rswa_exactness.py): Triton servers A full, B rswa_window=262144 K0 (R-SWA path, nothing
# hidden), C = B with --enforce-eager, D = W16k/K8k (arm a); prefill prompt_logprobs + greedy decode on one fixed trace.
# The window arms run only if B matches A (gate verdict written by the compare step is read by hand: the queue pauses).
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/models/memhole; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
ATTN_FLAG="--attention-backend TRITON_ATTN"; EXTRA_FLAG=""
serve() {  # $1 model dir, $2 head K, $3 name
  sudo -n docker rm -f memhole >/dev/null 2>&1
  sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=${2:-0} \
    -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $1 --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
    --reasoning-parser qwen3 --quantization compressed-tensors ${ATTN_FLAG} ${EXTRA_FLAG} --no-enable-prefix-caching \
    --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
  T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
      sudo -n docker logs memhole > $A/runs/$3.server_fail.log 2>&1; return 1; fi; done
}
# 1. finish arm (d) (started by queue2, whose parent was stopped so it cannot launch the window arms)
O=$A/runs/direct_xhigh_a1_eval120_vllm030_triton_full_gh200_20261008
while kill -0 494514 2>/dev/null; do sleep 60; done
kill 494513 2>/dev/null
sudo -n docker logs memhole > $O/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH direct_xhigh_a1_eval120_vllm030_triton_full_gh200_20261008" >> $SCHED
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
# 2. exactness gate
G=$A/runs/rswa_exactness_gh200_20261009; mkdir -p $G
[ -d $V/nvfp4-rswa262144 ] || python3 $M/scripts/lab/make_rswa_variant.py 262144 --base $NV --dst $V/nvfp4-rswa262144 > $G/variant.log 2>&1
TR=$(python3 - <<'PY'
import glob, gzip, json
best = None
for p in sorted(glob.glob('/lambda/nfs/east-3/arc2026-drm/runs/direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008/traces/*_0_a1.json.gz')):
    d = json.load(gzip.open(p, 'rt'))
    if len(d['messages']) == 1 and len(d.get('reasoning') or '') > 120000:
        best = p; break
print(best)
PY
)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START rswa_exactness gate (4 short Triton servers, ~1 h; trace $(basename $TR))" >> $SCHED
gate() {  # $1 tag, $2 model dir, $3 K, $4 extra flag, $5 prefill tokens
  EXTRA_FLAG="$4"
  if serve $2 $3 exact_$1; then
    python3 /home/ubuntu/arc2026-staged/memhole/rswa_exactness.py --trace $TR --out $G --tag $1 --prefill-tokens $5 >> $G/run.log 2>&1
    sudo -n docker logs memhole > $G/server_$1.log 2>&1
  else echo "serve failed $1" >> $G/run.log; fi
  sudo -n docker rm -f memhole >/dev/null 2>&1; EXTRA_FLAG=""
}
gate A $NV 0 "" 30000
gate B $V/nvfp4-rswa262144 0 "" 30000
gate C $V/nvfp4-rswa262144 0 "--enforce-eager" 30000
gate A12 $NV 0 "" 12000
gate D $V/nvfp4-rswa16384 8192 "" 12000
python3 /home/ubuntu/arc2026-staged/memhole/rswa_exactness.py --out $G --compare A B C > $G/compare_ABC.txt 2>&1
python3 /home/ubuntu/arc2026-staged/memhole/rswa_exactness.py --out $G --compare A12 D > $G/compare_A12D.txt 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH rswa_exactness gate (results $G/compare_*.txt); window arms wait for review" >> $SCHED
echo GATE_DONE >> $G/run.log
# 3. while the gate is reviewed: second-guess replicate (seed 2000) on the Kaggle build (0.30 default backend, full attention)
ATTN_FLAG=""
SG=$A/runs/second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009; mkdir -p $SG
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START second_guess replicate seed 2000 (noise check of +10/97)" >> $SCHED
if serve $NV 0 sg_replicate; then
  DIRECT_ARM_DIR=$D python3 $D/replay_second_guess.py $A/runs/direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/traces $SG \
    --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 --max-tokens 16384 --concurrency 16 --seed 2000 > $SG/run.log 2>&1
fi
sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH second_guess replicate seed 2000" >> $SCHED
