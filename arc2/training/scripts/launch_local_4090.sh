#!/usr/bin/env bash
# Launch full SFT run on local 4090 (much slower than Spark/H100)
# Usage: ./scripts/launch_local_4090.sh <run_name> [args...]
set -euo pipefail
RUN_NAME="${1:-sft_v1}"
shift || true

cd /home/son/GitHub/autoresearch-arena
PYTHONNOUSERSITE=1 nohup /home/son/anaconda3/envs/arc2/bin/python \
    -m arc2.training.train_sft \
    --output-dir arc2/training/checkpoints/$RUN_NAME \
    --num-epochs 1 \
    --max-length 4096 \
    --gradient-accumulation 8 \
    --logging-steps 25 \
    --save-steps 500 \
    --eval-steps 500 \
    $@ \
    > /tmp/sft_${RUN_NAME}_4090.log 2>&1 &
echo "launched on 4090; pid: $!"
echo "log:        /tmp/sft_${RUN_NAME}_4090.log"
echo "checkpoint: arc2/training/checkpoints/$RUN_NAME"
