#!/bin/bash
# RFT LoRA round 2: exact gradients (torch_segmented) + harder data = correct xhigh traces from 45 eval90 tasks (56) and
# training-task correct traces >= 25k tokens (294); 48k-token rows (retry at 32k on OOM); 1 epoch, lr 1e-4, r32.
# Eval: NVFP4 + LoRA (MTP) on the clean panel holdout30 + the other 45 eval90 tasks (116 outputs), attempt 1.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm
W=$A/runs/rft2_lora_r32_20261008; mkdir -p $W/sel; PY=$A/qwen35_27b_train/venv/bin/python; LOG=$W/queue.log
BASE=$A/models/Qwen3.8-27B-1d4bf0f2-20260829; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
until grep -q "FINISH direct_xhigh_uncapped_a2_chain2_modelsampling\|STOPPED direct_xhigh_uncapped_a2_chain2_modelsampling" $SCHED; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START rft2_lora_r32_20261008 (exact-gradient LoRA on hard traces ~10 h, eval ~3 h)" >> $SCHED
exec 9>/home/ubuntu/gh200_gpu.lock; flock -w 900 9 || { echo "lock busy" >> $LOG; exit 1; }
python3 - <<PY
import json, shutil, os
runs={"rft_traces_arc2train_xhigh_a1_gh200_20261005":"$A/runs/rft_traces_arc2train_xhigh_a1_gh200_20261005/traces",
      "eval90_traces_gh200_20261006":"$A/runs/direct_xhigh_uncapped_a2_eval90_traces_gh200_20261006/traces",
      "eval90_modelsampling_gh200_20261007":"$A/runs/direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007/traces"}
n=0
for k in json.load(open("$W/keep.json")):
    src=os.path.join(runs[k["run"]], k["file"])
    if os.path.exists(src): shutil.copy(src, "$W/sel/"+k["run"][:12]+"_"+k["file"]); n+=1
print("copied", n)
PY
$PY $D/fastmtp/traces_to_jsonl.py --tokenizer $BASE --traces $W/sel --out $W/rows_48k.jsonl --max-len 49152 --window 49152 >> $LOG 2>&1
$PY $D/fastmtp/traces_to_jsonl.py --tokenizer $BASE --traces $W/sel --out $W/rows_32k.jsonl --max-len 32768 --window 32768 >> $LOG 2>&1
train() {  # $1 rows file
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $D/rft/train_trace_lora.py --kernel-profile torch_segmented \
    --offload-activations --ce-chunk 1024 --model $BASE --rows $1 --out $W --lr 1e-4 --epochs 1 --r 32 --alpha 64 \
    --grad-accum 8 --max-len 49152 --eval-rows 16 --save-every 15 > $W/train.out 2>&1
}
if ! train $W/rows_48k.jsonl; then
  echo "48k train failed; retry at 32k" >> $LOG; mv $W/train.out $W/train_48k_failed.out; mv $W/train_log.jsonl $W/train_log_48k_failed.jsonl 2>/dev/null
  train $W/rows_32k.jsonl || { echo "train failed" >> $LOG; exit 1; }
fi
$PY $D/rft/rename_adapter_for_vllm.py --adapter $W/final --out $W/final_vllm >> $LOG 2>&1 || exit 1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: rft2 trained; eval NVFP4+LoRA on eval75" >> $SCHED
NAME=direct_xhigh_a1_eval75_nvfp4_rft2_gh200_20261008; OUT=$A/runs/$NAME; mkdir -p $OUT
sudo -n docker rm -f rft-serve >/dev/null 2>&1
sudo -n docker run -d --name rft-serve --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $A:$A -v $NV:/models/current:ro \
  -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm vllm/vllm-openai:v0.29.0 --model /models/current --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 38654705664 --max-num-batched-tokens 32768 \
  --max-num-seqs 16 --reasoning-parser qwen3 --quantization compressed-tensors --enable-lora --max-lora-rank 32 \
  --lora-modules rft=$W/final_vllm rft1e4=$A/runs/rft_lora_r32_lr1e4_20261007/final_vllm --speculative-config '{"method":"mtp","num_speculative_tokens":2}' > $W/serve.start 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10; [ $(( $(date +%s) - T0 )) -gt 1800 ] && { echo "serve failed" >> $LOG; exit 1; }; done
# LoRA must actually change the model: compare prompt logprobs on a training row (base vs each adapter); abort if not.
python3 - > $W/lora_applied_check.json <<PY || { echo "LoRA NOT APPLIED; eval aborted" >> $LOG; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: ABORT rft2 eval (LoRA not applied)" >> $SCHED; sudo -n docker rm -f rft-serve >/dev/null 2>&1; exit 1; }
import json, sys, urllib.request
ids = json.loads(open("$W/rows_32k.jsonl").readline())["input_ids"][:3000]
def lp(m):
    b = {"model": m, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18081/v1/completions",
        data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=600))
    return [list(x.values())[0]["logprob"] if x else 0.0 for x in r["choices"][0]["prompt_logprobs"]]
base = lp("qwen38-nvfp4"); out = {"tokens": len(base), "sum_logprob_base": sum(base)}
for m in ("rft", "rft1e4"):
    v = lp(m); d = [abs(a - b) for a, b in zip(v, base)]
    out[m] = {"sum_logprob": sum(v), "mean_abs_diff": sum(d) / len(d), "max_abs_diff": max(d)}
print(json.dumps(out))
sys.exit(0 if out["rft"]["mean_abs_diff"] > 1e-3 else 1)
PY
cat $W/lora_applied_check.json >> $LOG
python3 $D/direct_arm.py --challenges $D/eval75_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model rft \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 46800 --save-traces > $OUT/direct.log 2>&1
sudo -n docker logs rft-serve > $OUT/server.log 2>&1; sudo -n docker rm -f rft-serve >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH rft2_lora_r32_20261008" >> $SCHED
