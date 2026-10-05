#!/bin/bash
# Download the HyperQwen base checkpoint (dbirks/Qwen3.8-27B-W4A16-AutoRound) with the HF token from .env.
set -a; . <(grep -E "^HF_TOKEN=" /home/jcole75/arc2026/.env); set +a
export HF_HOME=/media/jcole75/8T/arc2026-cache/hf
exec /home/jcole75/vllm030-3090-env/bin/hf download "${1:-dbirks/Qwen3.8-27B-W4A16-AutoRound}" --local-dir "${2:-/home/jcole75/models/Qwen3.8-27B-W4A16-AutoRound}"
