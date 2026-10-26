#!/bin/bash
# dots3-note-prev quick prune speed test on the GH200 (Jack 10-26 08:45): speed-only uniform keep-K mask (lowest router bias) ->
# prune_experts (FP8) -> convert_fp8_moe_to_wna16 --bits 4 -> serve on vLLM 0.30 TP1 without offload -> smoke prompts -> decode
# tok/s at depth (LANES_LIST) -> KV pool from the server log.  usage: K=96 bash q76_dots3_prune_speed.sh
set -u
K=${K:-96}; SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; SRC=/home/ubuntu/models/dots3-note-prev-fp8
PF=/home/ubuntu/models/dots3-keep${K}-fp8; P4=/home/ubuntu/models/dots3-keep${K}-int4
NAME=dots3_keep${K}_speed_$(TZ=America/Chicago date +%Y%m%d_%H%M); OUT=/home/ubuntu/runs/$NAME; mkdir -p $OUT
PORT=18097; C=arc2-dots3-speed; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 keep$K int4 prune speed test; container $C port $PORT)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
DK="sudo -n docker run --rm --gpus all --ipc=host -v /home/ubuntu/models:/home/ubuntu/models -v $R:$R:ro -v $OUT:$OUT --entrypoint python3 $IMG"
step() { echo "$(ct) $*" | tee -a $OUT/steps.txt; }
MASK=$OUT/keep${K}_bias.json
$DK $R/mask_by_bias.py $SRC $K $MASK > $OUT/mask.log 2>&1 || { echo "mask FAILED"; tail -5 $OUT/mask.log; exit 1; }
step "mask $(cat $OUT/mask.log | tail -1)"
if [ ! -f $PF/PRUNE_RECEIPT.json ]; then python3 $R/prune_experts.py $SRC $MASK $PF > $OUT/prune.log 2>&1 || { step "prune FAILED"; tail -5 $OUT/prune.log; exit 1; }; fi
step "pruned $(du -shL $PF | cut -f1)"
if [ ! -f $P4/CONVERT_RECEIPT.json ]; then
  T=$(date +%s); $DK $R/convert_fp8_moe_to_wna16.py $PF $P4 --bits 4 --group 128 --device cuda > $OUT/convert.log 2>&1 || { step "convert FAILED"; tail -5 $OUT/convert.log; exit 1; }
  step "converted in $(( $(date +%s) - T )) s, $(du -sh $P4 | cut -f1), $(python3 -c "import json;print(json.load(open('$P4/CONVERT_RECEIPT.json'))['expert_rel_err_mean'])")"
fi
serve() {
  sudo -n docker rm -f $C >/dev/null 2>&1
  sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v $P4:/models/dots3:ro --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/dots3 --served-model-name dots3 \
    --host 127.0.0.1 --port $PORT --tensor-parallel-size 1 --max-model-len 98304 --max-num-seqs ${MAXSEQS:-32} \
    --gpu-memory-utilization ${UTIL:-0.92} --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' "$@" > $OUT/docker_run.out 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $OUT/server_fail$1.log 2>&1; return 1; fi; done
  step "server ready in $(( $(date +%s) - T0 )) s ($*)"
}
serve --kv-cache-dtype fp8 || { step "fp8 KV failed (server_fail--kv-cache-dtype.log); retrying with auto KV"; serve || { step "serve FAILED"; exit 1; }; }
sudo -n docker logs $C 2>&1 | grep -E "KV cache size|Maximum concurrency|Model loading took|model weights took|Available KV" | sed 's/.*\] //' | sort -u | tee -a $OUT/steps.txt
for q in "What is 17 * 23? Answer briefly." "Name three primary colors." "Write one sentence about the ocean."; do
  curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"dots3\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":400,\"temperature\":0}" >> $OUT/smoke.jsonl; echo >> $OUT/smoke.jsonl
done
python3 -c "
import json
for l in open('$OUT/smoke.jsonl'):
    l=l.strip()
    if not l: continue
    r=json.loads(l); m=r['choices'][0]['message']; print(repr((m.get('content') or '')[:200]), '| reasoning', len(m.get('reasoning_content') or m.get('reasoning') or ''))" | tee -a $OUT/steps.txt
claimed && exit 75
sudo -n docker run --rm --network host -v $R:$R:ro -v $OUT:$OUT -v $P4:/models/dots3:ro --entrypoint python3 $IMG $R/speed_dots3.py \
  http://127.0.0.1:$PORT dots3 /models/dots3 $R/arc-agi-2_training_challenges.json $OUT/speed.json --lanes ${LANES_LIST:-8,16,32} \
  --depth ${DEPTH:-40000} > $OUT/speed.log 2>&1
step "speed rc=$?"; tail -4 $OUT/speed.log | tee -a $OUT/steps.txt
sudo -n docker logs $C > $OUT/server.log 2>&1
