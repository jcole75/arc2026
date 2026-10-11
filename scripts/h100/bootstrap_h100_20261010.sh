#!/bin/bash
# Bootstrap the Lambda 1x H100 SXM burst machine (no NFS in us-south-2): docker image, public NVFP4 weights from
# Hugging Face (no tokens copied), staged scripts from the repo. Run on the instance as ubuntu. Idempotent.
set -euo pipefail
S=/home/ubuntu/arc2026-staged; M=/home/ubuntu/models; mkdir -p $S $M /home/ubuntu/runs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command -v docker >/dev/null || { echo "docker missing"; exit 1; }
sudo docker pull vllm/vllm-openai:v0.30.0 >/dev/null && echo "image ok"
# public weights (unsloth NVFP4; the Kaggle copy is byte-identical per docs); no HF token on purpose
python3 -m pip install -q --user "huggingface_hub>=0.25" 2>/dev/null || python3 -m pip install -q --user --break-system-packages "huggingface_hub>=0.25"
export HF_HUB_ENABLE_HF_TRANSFER=0
python3 - <<'PY'
from huggingface_hub import snapshot_download
p=snapshot_download("unsloth/Qwen3.8-27B-NVFP4", local_dir="/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4", max_workers=8)
print("model at", p)
PY
ls /home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4 | head -5
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: bootstrap done" >> /home/ubuntu/H100_SCHEDULE.md
echo BOOTSTRAP_DONE
