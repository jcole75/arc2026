#!/usr/bin/env bash
# Launch full SFT run on DGX Spark gx10-a108
# Usage: ./scripts/launch_spark_full.sh <run_name> [args...]
set -euo pipefail
RUN_NAME="${1:-sft_v1}"
shift || true

ssh gx10-a108.tail57a229.ts.net "
cd /home/son
nvidia-smi --query-gpu=memory.used --format=csv,noheader
PYTHONNOUSERSITE=1 PYTHONPATH=/home/son nohup /home/son/arc2-venv/bin/python \
    -m arc2.training.train_sft \
    --output-dir /home/son/arc2/training/checkpoints/$RUN_NAME \
    --num-epochs 1 \
    --max-length 4096 \
    --gradient-accumulation 4 \
    --per-device-batch-size 1 \
    --logging-steps 25 \
    --save-steps 500 \
    --eval-steps 500 \
    $@ \
    > /tmp/sft_${RUN_NAME}_spark.log 2>&1 &
echo \"launched on Spark; pid: \$!\"
echo \"log:        /tmp/sft_${RUN_NAME}_spark.log\"
echo \"checkpoint: /home/son/arc2/training/checkpoints/$RUN_NAME\"
"
