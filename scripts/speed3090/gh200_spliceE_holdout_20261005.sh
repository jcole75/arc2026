#!/bin/bash
# GH200 (ARC-2, under the shared lock): holdout30 accuracy of splice E (NVFP4 except AutoRound 4-bit linear-attention
# projections; NLL gap to NVFP4 0.0061 vs AutoRound's 0.0199). Same protocol as the AutoRound reference (queue8):
# xhigh, 1 attempt, 120k cap, vLLM 0.29 docker via gh200_direct_run.sh.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=$D/queue9.log
NAME=direct_spliceE_xhigh_120k_a1_gh200_20261005; MODELDIR=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-splice-E; SERVED=qwen38-spliceE
grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED && { echo "ARC-3 claimed; skip" >> $LOG; exit 0; }
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4#$MODELDIR#" \
    -e "s/--served-model-name qwen38-nvfp4/--served-model-name $SERVED/" -e "s/--model qwen38-nvfp4/--model $SERVED/" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 120000 --attempts 1/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 30000/" $D/gh200_direct_run.sh > $D/run_$NAME.sh
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~2 h; container direct-gh200; preemptible: ARC-3 may append '- <date> <time> ARC-3: CLAIMS GPU' and stop container direct-gh200)" >> $SCHED
echo "$(date -u +%FT%TZ) start $NAME" >> $LOG
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh >> $LOG 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED; echo "$(date -u +%FT%TZ) end $NAME" >> $LOG
