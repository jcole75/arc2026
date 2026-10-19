#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/lambda/nfs/east-3/arc2026-drm
WORK=$ROOT/runs/rlvr48_quant_probe_20260922
PY=$ROOT/runs/arc2_rlvr_setup_20260917_r1/venv-lego/bin/python
mkdir -p "$WORK"
exec >"$WORK/pipeline.log" 2>&1
trap 'echo "FAILED line $LINENO" > "$WORK/FAILED"' ERR
printf 'waiting_for_gpu\n' > "$WORK/PHASE"
exec 9>"$ROOT/runs/arc2_rlvr_setup_20260917_r1/gpu.lock"
flock 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo 'GPU occupied without shared lock'; exit 75; fi
printf 'quantizing\n' > "$WORK/PHASE"
PYTHONPATH=/home/ubuntu/rlvr48-quant-deps "$PY" /tmp/quantize_rlvr48_mixed_20260922.py
server=''
cleanup(){ if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi; }
trap cleanup EXIT
for arm in checkpoint48 base; do
 model=$ROOT/models/qwen38-rlvr48-mixed-nvfp4-20260922
 [[ "$arm" != base ]] || model=$ROOT/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
 printf 'serving_%s\n' "$arm" > "$WORK/PHASE"
 "$PY" -m vllm.entrypoints.openai.api_server --model "$model" --tokenizer "$ROOT/runs/arc2_rlvr_setup_20260917_r1/reference-tokenizer" --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18081 --max-model-len 262144 --max-num-seqs 15 --max-num-batched-tokens 24576 --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' >"$WORK/$arm-server.log" 2>&1 &
 server=$!
 ready=0
 for i in $(seq 1 900); do
  kill -0 "$server" || exit 77
  if curl -fsS http://127.0.0.1:18081/v1/models > "$WORK/$arm-models.json" 2>/dev/null; then ready=1; break; fi
  sleep 1
 done
 [[ "$ready" == 1 ]]
 printf 'benchmark_%s\n' "$arm" > "$WORK/PHASE"
 timeout 960 "$PY" /tmp/probe_rlvr48_serving_20260922.py "$WORK/$arm"
 cleanup;server=''
done
printf 'complete\n' > "$WORK/PHASE"
