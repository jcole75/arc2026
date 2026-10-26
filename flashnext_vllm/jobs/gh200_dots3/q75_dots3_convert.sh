#!/bin/bash
# dots3-note-prev FP8 -> compressed-tensors int{BITS} routed experts (FP8 dense kept) on the GH200 GPU (10-26).
# usage: bash q75_dots3_convert.sh [SRC] [OUT]   env: BITS (4), GROUP (128)
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap
SRC=${1:-/home/ubuntu/models/dots3-note-prev-fp8}; DST=${2:-/home/ubuntu/models/dots3-int${BITS:-4}-g${GROUP:-128}}
NAME=dots3_convert_int${BITS:-4}_$(TZ=America/Chicago date +%Y%m%d_%H%M); C=arc2-dots3-convert
ct() { TZ=America/Chicago date '+%F %H:%M'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(ct) ARC-2: START $NAME (dots3 FP8 -> int${BITS:-4} experts, $SRC -> $DST; container $C)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(ct) ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
mkdir -p $DST
sudo -n docker run --rm --name $C --gpus all --ipc=host -v $SRC:$SRC:ro -v $(dirname $DST):$(dirname $DST) -v $R:$R:ro \
  --entrypoint python3 vllm/vllm-openai:v0.30.0 $R/convert_fp8_moe_to_wna16.py $SRC $DST --bits ${BITS:-4} --group ${GROUP:-128} \
  --device cuda > $DST.convert.log 2>&1
rc=$?; echo "$(ct) convert rc=$rc; $(du -sh $DST | cut -f1)" | tee -a $DST.convert.log
tail -1 $DST.convert.log
