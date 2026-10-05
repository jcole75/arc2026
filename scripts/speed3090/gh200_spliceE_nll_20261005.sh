#!/bin/bash
# GH200 (ARC-2, under the shared lock for the GPU part): build splice E (NVFP4 except AutoRound linear-attention
# projections) on CPU, then teacher-forced NLL on the NVFP4 and AutoRound traces, like nll_fidelity_20261005.sh.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
OUT=/lambda/nfs/east-3/arc2026-drm/runs/nll_fidelity_20261005; M=/lambda/nfs/east-3/arc2026-drm/models
NV=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
TR=/lambda/nfs/east-3/arc2026-drm/runs/nvfp4_traces_20261005; IMG=vllm/vllm-openai:v0.29.0
sudo docker run --rm --cpus 16 -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v $D:$D -e SPLICE_NV=$NV \
  -e SPLICE_AR=$M/Qwen3.8-27B-W4A16-AR-lmh8 --entrypoint python3 $IMG $D/splice_quant.py E $M/Qwen3.8-27B-splice-E \
  > $OUT/build_E.log 2>&1 || { echo BUILD_E_FAILED >> $OUT/summary.txt; exit 1; }
grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED && { echo "ARC-3 claimed; skip" >> $OUT/summary.txt; exit 0; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START nll_spliceE_20261005 (~10 min; container nll-fid; preemptible)" >> $SCHED
run() {
  sudo docker rm -f nll-fid >/dev/null 2>&1
  sudo docker run -d --name nll-fid --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $M/Qwen3.8-27B-splice-E:/models/current:ro \
    -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm $IMG --model /models/current --served-model-name q27 \
    --host 127.0.0.1 --port 18083 --max-model-len 65536 --max-num-seqs 4 --quantization compressed-tensors --language-model-only \
    > $OUT/splice_E.docker.log 2>&1
  T0=$(date +%s)
  until curl -sf http://127.0.0.1:18083/health >/dev/null; do sleep 10; [ $(( $(date +%s) - T0 )) -gt 1200 ] && return 1; done
  for tr in nvfp4:$TR/traces.jsonl ar:$D/tr/traces_v2.jsonl; do
    sudo docker run --rm --network host -v $D:$D -v $TR:$TR -v $OUT:$OUT -v $NV:$NV:ro --entrypoint python3 $IMG \
      $D/tr/ppl_check.py --base-url http://127.0.0.1:18083 --model q27 --tokenizer $NV --traces ${tr#*:} --max-len 24576 \
      --out $OUT/ppl.jsonl --label "splice_E on ${tr%%:*} traces" 2>&1 | tail -1 >> $OUT/summary.txt
  done
}
export -f run; export D M OUT IMG NV TR
flock -w 900 /home/ubuntu/gh200_gpu.lock bash -c run
sudo docker logs nll-fid > $OUT/splice_E.server.log 2>&1; sudo docker rm -f nll-fid >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH nll_spliceE_20261005" >> $SCHED
echo SPLICE_E_DONE >> $OUT/summary.txt
