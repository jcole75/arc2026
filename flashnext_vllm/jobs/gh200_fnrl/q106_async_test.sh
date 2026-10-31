#!/bin/bash
# 10-31 async RL mechanics test on the GH200 (one GPU: generator server + trainer side by side, server never slept). Trainer resumes
# keep192 from the from-33 run's adapter_step47 in a new dir; fn_rl_gen keeps LANES samples in flight and loads each published version.
# One 96 GB GPU cannot hold the server at 64k lanes beside the trainer's ~60 GiB peak, so this is the mechanics test at MAXTOK 8192.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; OUT=$A/runs/${TESTNAME:-async_test_20261031}; RL=$OUT/rl; Q=$OUT/q
SRC=$A/runs/fnrl_k192_from33_20261030/rl; HY=$A/models/albucino-w4a16-fp8ple-c6af9fee; PR=$A/models/albucino-keep192-reapsum-tau
PORT=18100; CS=arc2-async-serve; CT=arc2-async-train; CG=arc2-async-gen; LOG=$OUT/test.txt
UTIL=${UTIL:-0.42}; LANES=${LANES:-16}; MAXTOK=${MAXTOK:-8192}; STEPS=${STEPS:-50}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
mkdir -p $RL $Q
if [ ! -f $RL/rl_log.jsonl ]; then
  for d in $SRC/adapter_step*; do k=${d##*step}; [ $k -le 47 ] || continue; mkdir -p $RL/adapter_step$k; cp $d/groups.jsonl $RL/adapter_step$k/ 2>/dev/null; done
  cp $SRC/adapter_step47/{adapter.safetensors,adapter.json,optimizer.pt} $RL/adapter_step47/
  python3 -c "import json; [print(l, end='') for l in open('$SRC/rl_log.jsonl') if json.loads(l)['step'] <= 47]" > $RL/rl_log.jsonl
fi
sudo -n docker rm -f $CS $CT $CG >/dev/null 2>&1
sudo -n docker run -d --name $CS --gpus all --ipc=host --network host -v $A:$A -v $R:$R:ro \
  -e VLLM_SERVER_DEV_MODE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e OMP_NUM_THREADS=4 -e ARC2_FNX_LOAD_DIAG=1 -e ARC2_FNX_QSA_FP8KV=1 \
  -e ARC2_FNX_PER_LAYER_EXPERTS=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e HF_HUB_OFFLINE=1 \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl $R/arc2_fnx_dptp_entry-*.whl && \
  exec python3 -m vllm.entrypoints.openai.api_server --model $PR --tokenizer $PR --served-model-name fnx --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend mp --language-model-only --max-model-len 98304 \
  --max-num-seqs $LANES --max-num-batched-tokens 8192 --gpu-memory-utilization $UTIL --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-cache-dtype float32 --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
  --cpu-offload-gb 0 --engram-config '{\"cpu_offload\": true}' --worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync" > /dev/null
t0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
  [ $(( $(date +%s) - t0 )) -gt 1800 ] || ! sudo -n docker ps -q -f name=$CS | grep -q . && { sudo -n docker logs $CS > $OUT/server_fail.log 2>&1; echo "$(ct) server failed" >> $LOG; exit 1; }; done
echo "$(ct) server ready ($(( $(date +%s) - t0 )) s, UTIL $UTIL, $LANES lanes): $(sudo -n docker logs $CS 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> $LOG
POOL="--challenges $R/arc-agi-2_evaluation_challenges.json --solutions $R/arc-agi-2_evaluation_solutions.json --outputs $R/pool_nvarc.json \
  --extra-challenges $R/synth_pool_nvarc_challenges.json --extra-solutions $R/synth_pool_nvarc_solutions.json --base-rates $R/base_rates_nvarc.json \
  --holdout $R/holdout.json --template $R/arcprize_system_prompt.txt --direct-arm $R/direct_arm.py"
IMG="--ipc=host --network host -v $A:$A -v $R:$R:ro -w $R/src -e PYTHONPATH=$R/src -e PYTHONDONTWRITEBYTECODE=1 -e FLA_FLASH_QLA=0 \
  -e FN_RL_EXACT_PIN=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=16 -e OMP_WAIT_POLICY=PASSIVE -e HF_HUB_OFFLINE=1 --entrypoint bash arc/moeprune-train:v1"
# trainer first: it publishes the starting version (v47) before the generator asks for work
sudo -n docker run -d --name $CT --gpus all $IMG -c "python3 -u -m scripts.router_kd.fn_rl --config $HY --dense $HY --experts dense --device cuda \
  --no-vision --kernels torch_segmented --segment-tokens 8192 --chunk 8192 --mask $R/masks/keep192_reapsum_tau.json --server http://127.0.0.1:$PORT \
  $POOL --out $RL --steps $STEPS --save-every 1000 --tasks-per-step 8 --n 8 --max-tokens $MAXTOK --pg-tokens headtail --pg-max-tokens 12288 \
  --pg-head-tokens 4096 --len-soft-start 32768 --len-penalty 0.5 --cap-penalty 0.5 --train-groups mixed --reward-mode correct_len \
  --early-stop-step 0 --paired-stop-step 0 --sampler weighted --zero-var-cooldown 1000 --cooldown-on correct --max-window ${MAXWIN:-16384} --lr 5e-6 \
  --sync-path $OUT/sync/merged.safetensors --async-queue $Q --async-groups ${AGROUPS:-4} --async-max-stale ${ASTALE:-3} > $OUT/fn_rl.log 2>&1" > /dev/null
echo "$(ct) trainer started" >> $LOG
until [ -f $Q/weights/latest.json ] || ! sudo -n docker ps -q -f name=$CT | grep -q .; do sleep 10; done
echo "$(ct) start weights published: $(cat $Q/weights/latest.json 2>/dev/null)" >> $LOG
sudo -n docker run -d --name $CG $IMG -c "python3 -u -m scripts.router_kd.fn_rl_gen --server http://127.0.0.1:$PORT --queue $Q $POOL \
  --n 8 --lanes $LANES --max-tokens $MAXTOK --max-ready 4 --temperature 1.0 > $OUT/gen.log 2>&1" > /dev/null
echo "$(ct) generator started (lanes $LANES, max_tokens $MAXTOK)" >> $LOG
while sudo -n docker ps -q -f name=$CT | grep -q .; do
  echo "$(ct) GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); ready $(ls $Q/ready 2>/dev/null | wc -l); steps $(tail -1 $RL/rl_log.jsonl | cut -c1-12)" >> $OUT/mem.txt
  sleep 60; done
echo "$(ct) trainer ended" >> $LOG; touch $Q/STOP; sudo -n docker rm -f $CG >/dev/null 2>&1
