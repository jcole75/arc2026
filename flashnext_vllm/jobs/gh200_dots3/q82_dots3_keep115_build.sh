#!/bin/bash
# dots3 keep115 REAP (reapsum, uniform) int4 build (Jack 10-26 17:45: "try reap 115 to get closer to the knee").  CPU only, no GPU or
# lock: prune the FP8 source with keep115_reapsum_uniform, then convert_fp8_moe_to_wna16 --device cpu inside the vLLM image (no --gpus;
# the host has no compressed-tensors).  The KL rung on q78's keep192 traces is then q79 with RUNGS="reapsum:115" (it finds the
# CONVERT_RECEIPT and skips the build); masks are in $WS/masks115 and copied next to the other masks for q79.
set -u
R=/home/ubuntu/arc2026-staged/dots3_reap; SRC=/home/ubuntu/models/dots3-note-prev-fp8; WS=/home/ubuntu/runs/dots3_reap; W=$WS/build115
PF=/home/ubuntu/models/dots3-keep115-reapsum-fp8; P4=/home/ubuntu/models/dots3-keep115-reapsum-int4; IMG=vllm/vllm-openai:v0.30.0
mkdir -p $W; step() { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') $*" | tee -a $W/steps.txt; }
[ -s $WS/masks/keep115_reapsum_uniform.json ] || cp $WS/masks115/keep115_reapsum_*.json $WS/masks/
[ -f $PF/PRUNE_RECEIPT.json ] || { python3 $R/prune_experts.py $SRC $WS/masks/keep115_reapsum_uniform.json $PF > $W/prune.log 2>&1 || { step "prune FAILED"; exit 1; }; }
step "pruned: $(tail -1 $W/prune.log | cut -c1-200)"
sudo -n docker run --rm --ipc=host -e CUDA_VISIBLE_DEVICES= -v /home/ubuntu/models:/home/ubuntu/models -v $R:$R:ro --entrypoint python3 $IMG \
  $R/convert_fp8_moe_to_wna16.py $PF $P4 --bits 4 --group 128 --device cpu > $W/convert.log 2>&1 || { step "convert FAILED"; tail -3 $W/convert.log; exit 1; }
step "converted: $(tail -1 $W/convert.log | cut -c1-300)"
rm -rf $PF; du -sh $P4 | tee -a $W/steps.txt
