#!/bin/bash
# Pre-flight on the GH200, no claim (research/router_kd_pilot_runbook.md step P2): build the image, run the CPU tests in it, check the dense
# source against Intel, and (only when the GPU is idle and the lock is free) a ~1 min CUDA equivalence + speed check of the bulk expert path
# against the per-expert loop.  Run as ubuntu: bash /home/ubuntu/arc3-staged/router-kd/scripts/router_kd/gh200/preflight.sh
source "$(dirname "$0")/common.sh"
OUT=$A/preflight; mkdir -p $OUT
sudo -n docker build -t $IMG -f $SRC/scripts/router_kd/gh200/Dockerfile $SRC/scripts/router_kd/gh200 > $OUT/build.log 2>&1 || { echo "image build failed"; exit 20; }
grep -E "^fla " $OUT/build.log | tail -1
dock tests $OUT pytest -q -p no:cacheprovider tests/test_router_kd_w4.py tests/test_router_kd_fast_experts.py tests/test_router_kd_long_context.py \
  tests/test_router_kd_pipeline.py || { echo "CPU tests failed: $OUT/tests.log"; exit 21; }
NET=host dock check_dense $OUT scripts.router_kd.check_dense --dense /models/nvfp4 --intel-index $A/meta/model.safetensors.index.json \
  --out $OUT/check_dense.json || { echo "dense source differs from Intel: $OUT/check_dense.json"; exit 22; }
# bulk vs loop on CUDA at the real shapes (320 experts, 8k tokens, bf16; then the int3 requant on a small bank); exits 3 on a mismatch.
# The GPU is ARC-2's outside our claims, so this runs only with PREFLIGHT_GPU=1 (inside a claim); kd_run.sh runs it after its claim.
if [ "${PREFLIGHT_GPU:-0}" = 1 ] && gpu_idle; then  # opt-in only (inside an ARC-3 claim): never touch ARC-2's GPU unclaimed
  ( flock -n 9 || exit 99
    dock bench_experts $OUT --gpu scripts.router_kd.bench_experts --device cuda --experts 320 --tokens 8192 --check \
      --out $OUT/bench_experts.json || exit 24
    dock bench_experts_int3 $OUT --gpu scripts.router_kd.bench_experts --device cuda --experts 64 --tokens 2048 --requant int3_humming \
      --check --out $OUT/bench_experts_int3.json || exit 24 ) 9>$LOCK
  rc=$?
else
  rc=99
fi
case $rc in
  0) python3 -c "import json; r=json.load(open('$OUT/bench_experts.json')); print('expert paths (tok/s no-grad/grad):', {k: (v['nograd_tok_s'], v.get('grad_tok_s')) for k, v in r['paths'].items()}, 'bulk gemm', r['paths']['bulk']['gemm'])" ;;
  99) echo "CUDA expert bench skipped (GPU busy or lock held); kd_run.sh runs it after its claim" ;;
  *) echo "bulk expert path differs from the loop on CUDA (or the bench failed): $OUT/bench_experts*.log"; exit 24 ;;
esac
df -h / $A | tail -2; free -g | head -2
echo "PREFLIGHT OK"
