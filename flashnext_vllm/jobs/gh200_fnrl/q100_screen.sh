#!/bin/bash
# 10-30 20:30 (Jack: "we are going to switch RL over, so you can start screening now on the gh200"): after keep192 step 40 saves, stop
# the GH200 RL (wrappers first, then containers; dir kept; the RL moves to the GB300 from step 40), then screen RL pool candidates on
# the RL server stack: keep192 prune + merged_step40 overlay (arc_load, as the RL syncs it), no skip-4, direct_arm prompt + parser.
#   stage 1: every target, n=2, 16k, T 0.6, top_p 1.0, 128 lanes -> drop outputs solved twice
#   stage 2: the rest (capped-twice last), n=4, 64k, T 0.6, 64 lanes, solved once in stage 1 first; hard stop after STAGE2_H (6) hours
#            or at STAGE2_END (CT, e.g. "05:00"), whichever is first; every 2 h (and at the end) partial base rates + the merged pool
#            files (build_pool.py, tag nvarc, <= 3 per family) are written to $S/pool_out and copied into the staged dir for line E
# Records: $S/stage{1,2}_records.jsonl (resumable); base rates: $S/base_rates_screen2.json (0 < p < 1 in stage 2).  No schedule line.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; S=/home/ubuntu/rl_screen_20261030; LOG=$S/q100.txt
RL=$A/runs/fnrl_k192_from33_20261030/rl; K=${K:-40}; PR=$A/models/albucino-keep192-reapsum-tau; PORT=18100; CS=arc2-screen-serve
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
stable() { local f=$RL/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
serve() {   # $1 = lanes
  sudo -n docker rm -f $CS >/dev/null 2>&1
  sudo -n docker run -d --name $CS --gpus all --ipc=host --network host -v $A:$A -v $R:$R:ro \
    -e VLLM_SERVER_DEV_MODE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e OMP_NUM_THREADS=4 -e ARC2_FNX_LOAD_DIAG=1 -e ARC2_FNX_QSA_FP8KV=1 \
    -e ARC2_FNX_PER_LAYER_EXPERTS=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e HF_HUB_OFFLINE=1 \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl $R/arc2_fnx_dptp_entry-*.whl && \
    exec python3 -m vllm.entrypoints.openai.api_server --model $PR --tokenizer $PR --served-model-name fnx --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend mp --language-model-only --max-model-len 98304 \
    --max-num-seqs $1 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.88 --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-cache-dtype float32 --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
    --cpu-offload-gb 0 --engram-config '{\"cpu_offload\": true}' --worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync" >/dev/null
  local t0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
    [ $(( $(date +%s) - t0 )) -gt 2700 ] || ! sudo -n docker ps -q -f name=$CS | grep -q . && { sudo -n docker logs $CS > $S/server_fail.log 2>&1; echo "$(ct) server failed" >> $LOG; return 1; }; done
  r=$(curl -s -X POST http://127.0.0.1:$PORT/collective_rpc -H 'Content-Type: application/json' -d "{\"method\": \"arc_load\", \"args\": [\"$RL/merged_step$K.safetensors\"]}")
  echo "$(ct) server ready ($1 lanes); arc_load merged_step$K: ${r:0:300}" >> $LOG
  echo "$r" | grep -q tensors || { echo "$(ct) overlay load failed" >> $LOG; return 1; }
}
CL="python3 -u $S/screen_client.py"
COMMON="--challenges $S/screen2_challenges.json --solutions $S/forge_screen_solutions.json $S/arc2train_hard_solutions.json \
  --exclude $R/arc-agi-2_evaluation_challenges.json $R/holdout.json --template $R/arcprize_system_prompt.txt --direct-arm $R/direct_arm.py"
if [ "${SKIPSTOP:-0}" != 1 ]; then
  echo "$(ct) armed: waiting for keep192 step $K" >> $LOG
  until stable $K && [ -f $RL/merged_step$K.safetensors ]; do sleep 20; done
  for pid in $(pgrep -f "^bash .*(q93_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do kill -KILL $pid 2>/dev/null; done
  tmux kill-session -t arc2-fnrl-q99 2>/dev/null; tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null
  sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
  for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
  echo "$(ct) keep192 RL stopped at step $K (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1))" >> $LOG
fi
serve 128 || exit 1
$CL sample $COMMON --targets $S/screen2_targets.json --out $S/stage1_records.jsonl --n 2 --max-tokens 16384 --temperature 0.6 --top-p 1.0 \
  --concurrency 128 >> $LOG 2>&1
$CL summarize --records $S/stage1_records.jsonl --out $S/base_rates_stage1.json --survivors $S/stage1_survivors.json >> $LOG 2>&1
python3 - $S/stage1_records.jsonl $S/stage1_survivors.json $S/stage2_targets.json <<'PY' >> $LOG
import json, sys
by = {}
for l in open(sys.argv[1]):
    r = json.loads(l); by.setdefault((r["task"], r["test"]), []).append(r)
surv = [tuple(x) for x in json.load(open(sys.argv[2]))]
key = lambda o: (-sum(r["correct"] for r in by[o]), sum(r["finish"] == "length" for r in by[o]))   # solved once first, capped last
order = sorted(surv, key=key)   # capped twice at 16k kept, last (coordinator 10-30 correction: 16k caps are normal for ~40k answers)
json.dump([list(o) for o in order], open(sys.argv[3], "w"))
print(f"stage 2: {len(order)} outputs; solved once in stage 1: {sum(key(o)[0] == -1 for o in order)}; capped twice (last): {sum(key(o)[1] == 2 for o in order)}")
PY
echo "$(ct) stage 1 done" >> $LOG
serve 64 || exit 1
merge() {   # partial base rates (complete outputs only: n = 4) + merged pool files; NVARC band folded in when $S/nvarc/ has its files
  python3 - $S/stage2_records.jsonl $S/stage2_complete.jsonl <<'PY'
import json, sys
by = {}
for l in open(sys.argv[1]):
    r = json.loads(l); by.setdefault((r["task"], r["test"]), []).append(r)
with open(sys.argv[2], "w") as f:
    for rs in by.values():
        if len(rs) >= 4:
            f.write("".join(json.dumps(r) + "\n" for r in rs[:4]))
PY
  $CL summarize --records $S/stage2_complete.jsonl --out $S/base_rates_screen2.json >> $LOG 2>&1
  NB=$S/base_rates_screen2.json; NC="$S/screen2_challenges.json"; NS="$S/forge_screen_solutions.json $S/arc2train_hard_solutions.json"
  [ -f $S/nvarc/base_rates.json ] && { NB="$NB $S/nvarc/base_rates.json"; NC="$NC $S/nvarc/challenges.json"; NS="$NS $S/nvarc/solutions.json"; }
  mkdir -p $S/pool_out
  python3 $S/build_pool.py --staged $R --tag nvarc --new-challenges $NC --new-solutions $NS --new-base $NB --out $S/pool_out >> $LOG 2>&1 \
    && cp $S/pool_out/*_nvarc*.json $S/pool_out/pool_nvarc.json $R/ 2>/dev/null && echo "$(ct) merged pool written (staged for line E)" >> $LOG
}
END=$(( $(date +%s) + ${STAGE2_H:-6} * 3600 )); [ -n "${STAGE2_END:-}" ] && { e2=$(TZ=America/Chicago date -d "${STAGE2_END}" +%s); [ $e2 -lt $(date +%s) ] && e2=$((e2 + 86400)); [ $e2 -lt $END ] && END=$e2; }
echo "$(ct) stage 2 runs until $(TZ=America/Chicago date -d @$END '+%F %H:%M') CT" >> $LOG
$CL sample $COMMON --targets $S/stage2_targets.json --out $S/stage2_records.jsonl --n 4 --max-tokens 65536 --temperature 0.6 --top-p 1.0 \
  --concurrency 64 >> $LOG 2>&1 &
SP=$!; last=$(date +%s)
while kill -0 $SP 2>/dev/null; do
  [ $(date +%s) -ge $END ] && { kill $SP; echo "$(ct) stage 2 hard stop" >> $LOG; break; }
  [ $(( $(date +%s) - last )) -ge 7200 ] && { merge; last=$(date +%s); }
  sleep 60; done
wait $SP 2>/dev/null; merge
echo "$(ct) stage 2 done" >> $LOG
