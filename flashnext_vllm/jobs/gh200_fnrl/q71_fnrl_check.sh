#!/bin/bash
# ARC-2 FN RL check on the GH200 (2026-10-25/26): Albucino W4A16 + FP8 PLE pruned to keep256_reapsum_tau (as served), BF16 dense,
# vLLM 0.30 + our plugins with sleep mode + the weight-sync extension; then (1) rl_check.py (sleep/wake, weight sync, HF vs vLLM
# logprobs) and, if it passes, (2) fn_rl.py STEPS (default 1) on the RL pool with grad-throughput logging.  Stops at an ARC-3 claim.
# MASKN=keep192_reapsum_tau (10-27, Jack: RL on FN pruned to 192) picks another mask from masks/; STOP_CT=19:40 stops training then.
# Start: bash q71_fnrl_check.sh   (env: MASKN, STOP_CT, STEPS, SAVE, RLOUT (resume dir), SKIPCHECK, TPS, N, MAXTOK, PGTOK/PGMAX/PGHEAD, KERNELS, KPARITY/KCAND/PCAND (JSON)/KADOPT, SEGTOK, CHUNK, AUTOTUNE (candidates JSON)/ATSAMPLES, LENSOFT/LENPEN/CAPPEN, PASSK, POOLF/XCH/XSOL (pool files), SERVE_ENV, TRAINGROUPS, AWW, FULLCHECK)
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm; R=/home/ubuntu/arc2026-staged/fnrl_20261025
NAME=fnrl_check_$(TZ=America/Chicago date +%Y%m%d_%H%M); OUT=$A/runs/$NAME; mkdir -p $OUT
HY=$A/models/albucino-w4a16-fp8ple-c6af9fee; MASKN=${MASKN:-keep256_reapsum_tau}; PR=$A/models/albucino-${MASKN//_/-}
PORT=18100; CS=arc2-fnrl-serve; CT=arc2-fnrl-train; IMG_S=vllm/vllm-openai:v0.30.0; IMG_T=arc/moeprune-train:v1
ct() { TZ=America/Chicago date '+%F %H:%M'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
cleanup() { sudo -n docker rm -f $CS $CT >/dev/null 2>&1; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
# NOSCHED=1 (10-28): an in-place restart of a run whose START is already in the schedule writes no START/RELEASE/FAIL lines (ARC-3's
# waiter fires on any ARC-2 RELEASE line); the final RELEASE is then written by whatever ends the day (q90 with RELEASE_ON_END=1)
[ "${NOSCHED:-0}" = 1 ] && SCHED_W=/dev/null || SCHED_W=$SCHED
echo "- $(ct) ARC-2: START $NAME (FN RL $MASKN: rl_check + fn_rl ${STEPS:-1} step; containers $CS/$CT port $PORT)" >> $SCHED_W
trap 'cleanup; echo "- $(ct) ARC-2: RELEASE $NAME (GPU free)" >> $SCHED_W' EXIT
# 1. model: download + prune (CPU only; resumable)
if [ ! -f $HY/.complete ]; then
  sudo -n docker run --rm --network host -v $A/models:$A/models --entrypoint python3 $IMG_S -c "
from huggingface_hub import snapshot_download
snapshot_download('albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE', revision='c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da', local_dir='$HY',
                  allow_patterns=['*.safetensors', '*.json', '*.jinja', '*.txt'])" > $OUT/download.log 2>&1 && touch $HY/.complete || { echo "download failed"; exit 1; }
fi
if [ ! -f $PR/PRUNE_RECEIPT.json ]; then
  python3 $R/prune_experts.py $HY $R/masks/$MASKN.json $PR --allow-uneven > $OUT/prune.log 2>&1 || { echo "prune failed"; exit 1; }
fi
# 2. server (SERVE_ENV, 10-30: extra server env as space-separated K=V, e.g. the entry's skip-4 "ARC2_FNX_SKIP_EXPERTS=4 ARC2_FNX_SKIP_MIN_ROWS=8")
cleanup; SEA=""; for kv in ${SERVE_ENV:-}; do SEA="$SEA -e $kv"; done
sudo -n docker run -d --name $CS --gpus all --ipc=host --network host -v $A:$A -v $R:$R:ro \
  -e VLLM_SERVER_DEV_MODE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e OMP_NUM_THREADS=4 -e ARC2_FNX_LOAD_DIAG=1 -e ARC2_FNX_QSA_FP8KV=1 \
  -e ARC2_FNX_PER_LAYER_EXPERTS=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e HF_HUB_OFFLINE=1 $SEA \
  --entrypoint bash $IMG_S -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl $R/arc2_fnx_dptp_entry-*.whl && \
  exec python3 -m vllm.entrypoints.openai.api_server --model $PR --tokenizer $PR --served-model-name fnx --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend mp --language-model-only --max-model-len 98304 \
  --max-num-seqs ${LANES:-32} --max-num-batched-tokens 8192 --gpu-memory-utilization ${UTIL:-0.88} --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-cache-dtype float32 --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
  --cpu-offload-gb 0 --engram-config '{\"cpu_offload\": true}' --enable-sleep-mode \
  --worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync" > $OUT/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 2700 ] || ! sudo -n docker ps -q -f name=$CS | grep -q .; then
    sudo -n docker logs $CS > $OUT/server_fail.log 2>&1; echo "- $(ct) ARC-2: FAIL $NAME (serve)" >> $SCHED_W; exit 1; fi; done
echo "$(ct) server ready $(( $(date +%s) - T0 )) s" >> $OUT/steps.txt
# 3. trainer container (shares the host network for the server's HTTP API; transformers 5.18 as router_kd was validated with)
[ -n "${PCAND:-}" ] && echo "$PCAND" > $OUT/parity_candidate.json
TR="sudo -n docker run --rm --name $CT --gpus all --ipc=host --network host -v $A:$A -v $R:$R:ro -w $R/src \
  -e PYTHONPATH=$R/src -e PYTHONDONTWRITEBYTECODE=1 -e FLA_FLASH_QLA=0 -e FN_RL_EXACT_PIN=${FN_RL_EXACT_PIN:-1} -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 --entrypoint bash $IMG_T -c"
CHK="pip install -q --target /tmp/tf518 transformers==5.18.0 --no-deps && PYTHONPATH=/tmp/tf518:$R/src python3 -u $R/rl_check.py \
  --base http://127.0.0.1:$PORT --hybrid $HY --mask $R/masks/$MASKN.json --src $R/src \
  --challenges $R/arc-agi-2_evaluation_challenges.json --template $R/arcprize_system_prompt.txt --tasks ${CHECK_TASKS:-135a2760,136b0064}"
if [ "${SKIPCHECK:-0}" != 1 ]; then   # SKIPCHECK=1: a resume of a run whose gate already passed on this server stack
# gate: the tolerant prompt-logprob check (sleep/wake, identity sync, perturbed changes, restore); greedy-generation identity is not
# a valid test (fnxrlcheck-001: exact fingerprints, divergent greedy text)
$TR "$CHK --tolerant --out $OUT/rl_check_tolerant --sync-dir $OUT/sync_check" > $OUT/rl_check_tolerant.log 2>&1
echo "$(ct) rl_check --tolerant rc=$?" >> $OUT/steps.txt
python3 -c "import json,sys; p=json.load(open('$OUT/rl_check_tolerant/rl_check.json'))['pass']; print(p); sys.exit(0 if all(p.values()) else 1)" \
  >> $OUT/steps.txt 2>&1 || { echo "$(ct) tolerant rl_check FAILED: no RL" >> $OUT/steps.txt; exit 2; }
# informational on the GH200's kernels: HF vs vLLM per-token logprobs (c) and the INT8-policy gap (c2); never gates
[ "${FULLCHECK:-1}" = 1 ] && { $TR "$CHK --out $OUT/rl_check --sync-dir $OUT/sync_check" > $OUT/rl_check.log 2>&1; echo "$(ct) rl_check (info) rc=$?" >> $OUT/steps.txt; }
fi
claimed && { echo "ARC-3 claim: stop before RL" >> $OUT/steps.txt; exit 75; }
$TR "pip install -q --target /tmp/tf518 transformers==5.18.0 --no-deps && PYTHONPATH=/tmp/tf518:$R/src python3 -u -m scripts.router_kd.fn_rl \
  --config $HY --dense $HY --experts dense --device cuda --no-vision --kernels ${KERNELS:-torch_segmented} --mask $R/masks/$MASKN.json \
  --server http://127.0.0.1:$PORT --challenges $R/arc-agi-2_evaluation_challenges.json --solutions $R/arc-agi-2_evaluation_solutions.json \
  --outputs ${POOLF:-$R/pool.json} --extra-challenges ${XCH:-$R/synth_pool_20261025_challenges.json} --extra-solutions ${XSOL:-$R/synth_pool_20261025_solutions.json} \
  --holdout $R/holdout.json --template $R/arcprize_system_prompt.txt --direct-arm $R/direct_arm.py \
  --out ${RLOUT:-$OUT/rl} --steps ${STEPS:-1} --save-every ${SAVE:-5} --tasks-per-step ${TPS:-8} --n ${N:-8} --max-tokens ${MAXTOK:-65536} --pg-tokens ${PGTOK:-all} --pg-max-tokens ${PGMAX:-32768} \
  --len-soft-start ${LENSOFT:-49152} --len-penalty ${LENPEN:-0.5} --cap-penalty ${CAPPEN:-0} --passk-reward ${PASSK:-0} --train-groups ${TRAINGROUPS:-any} --allwrong-weight ${AWW:-1.0} --reward-mode ${REWARD:-legacy} \
  --early-stop-step ${ESTOP:-8} --paired-stop-step ${PAIREDSTOP:-0} --sampler ${SAMPLER:-uniform} --zero-var-cooldown ${COOLDOWN:-0} --cooldown-on ${COOLDOWN_ON:-shaped} \
  ${BASERATES:+--base-rates $BASERATES} ${PGHEAD:+--pg-head-tokens $PGHEAD} ${KPARITY:+--kernel-parity $KPARITY --kernel-candidate ${KCAND:-native}} ${PCAND:+--parity-candidate @$OUT/parity_candidate.json} ${SEGTOK:+--segment-tokens $SEGTOK} ${CHUNK:+--chunk $CHUNK} ${AUTOTUNE:+--autotune $AUTOTUNE --autotune-samples ${ATSAMPLES:-2}} ${KADOPT:+--kernel-adopt} \
  --max-window ${WIN:-16384} --lr ${LR:-1e-5} --sync-path $OUT/sync/merged.safetensors" > $OUT/fn_rl.log 2>&1 &
TP=$!
while kill -0 $TP 2>/dev/null; do   # an ARC-3 claim stops training (adapter + optimizer are saved every step; rerun with RLOUT to resume)
  claimed && { sudo -n docker rm -f $CT >/dev/null 2>&1; echo "$(ct) stopped for an ARC-3 claim" >> $OUT/steps.txt; break; }
  [ -n "${STOP_CT:-}" ] && [ $(date +%s) -ge $(TZ=America/Chicago date -d "today $STOP_CT" +%s) ] && {
    sudo -n docker rm -f $CT >/dev/null 2>&1; echo "$(ct) stopped at STOP_CT $STOP_CT" >> $OUT/steps.txt; break; }
  sleep 60; done
wait $TP; echo "$(ct) fn_rl rc=$?" >> $OUT/steps.txt
sudo -n docker logs $CS > $OUT/server.log 2>&1
