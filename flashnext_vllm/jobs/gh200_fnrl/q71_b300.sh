#!/bin/bash
# keep192 FN RL on a B300 (2026-10-30, if Son's B300 arrives): q71_fnrl_check.sh with the GH200 schedule/claim/flock logic removed,
# one GPU (GPU=0), A/R under /home/ubuntu as b300_transfer.sh lays them out, and the 10-30 recipe fixed (correct_len, soft length
# penalty from 32k, capped -0.5, LR 5e-6, mixed groups, weighted sampler, cooldown 3, head 4k + tail 8k, segment 8192 = the GH200
# autotune incumbent, no autotune).  B300 = x86_64 sm_100, GB300 = aarch64 sm_103 (10-30): the trainer image is rebuilt here unless
# `b300_transfer.sh images` loaded the GH200's (aarch64 only); run `smoke` before the bulk copy.
# usage:
#   bash q71_b300.sh smoke   # build the trainer image; tiny fla vs torch GDN forward+backward; serve keep192 for one request (needs
#                            # only the 31 GB keep192 prune + staged code; skipped with a note if the prune is not here yet)
#   bash q71_b300.sh run     # resume RLOUT from its last adapter_step: tolerant rl_check gate once (SKIPCHECK=1 skips), then fn_rl;
#                            # relaunches after a crash (ATTEMPTS, default 1000) until a stop
#   bash q71_b300.sh stop    # stop at the next step boundary (STOP file holds the current step; the trainer is killed once a later step is saved)
set -u
MODE=${1:?smoke|run|stop}
A=${A:-/home/ubuntu/arc2026-drm}; R=${R:-/home/ubuntu/arc2026-staged/fnrl_20261025}; GPU=${GPU:-0}
RLOUT=${RLOUT:-$A/runs/fnrl_k192_from33_20261030/rl}; STOPF=$RLOUT/STOP_B300; LOG=${LOG:-$A/runs/q71_b300.txt}
HY=$A/models/albucino-w4a16-fp8ple-c6af9fee; MASKN=keep192_reapsum_tau; PR=$A/models/albucino-${MASKN//_/-}
PORT=18100; CS=arc2-fnrl-serve; CT=arc2-fnrl-train; IMG_S=vllm/vllm-openai:v0.30.0; IMG_T=arc/moeprune-train:v1
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
cleanup() { sudo -n docker rm -f $CS $CT >/dev/null 2>&1; }
latest() { ls -d $RLOUT/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
stable() { local f=$RLOUT/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
mkdir -p $A/runs

build_image() {   # router_kd/gh200/Dockerfile, inline so the staged dir is all the B300 needs
  sudo -n docker image inspect $IMG_T >/dev/null 2>&1 && return 0
  local d; d=$(mktemp -d); cat > $d/Dockerfile <<'EOF'
FROM vllm/vllm-openai:v0.30.0
RUN pip install --no-cache-dir --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 \
 && pip install --no-cache-dir transformers==5.18.0 \
 && python3 -c "import fla, torch, transformers, triton; from transformers.models.qwen4_exp import modeling_qwen4_exp; print('fla', fla.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__)" \
 && python3 -c "import importlib.util as u; assert u.find_spec('flash_qla') is None, 'flash_qla present: set FLA_FLASH_QLA=0'"
ENTRYPOINT []
EOF
  sudo -n docker build -t $IMG_T $d
}

serve() {
  cleanup
  sudo -n docker run -d --name $CS --gpus "device=$GPU" --ipc=host --network host -v $A:$A -v $R:$R:ro \
    -e VLLM_SERVER_DEV_MODE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e OMP_NUM_THREADS=4 -e ARC2_FNX_LOAD_DIAG=1 -e ARC2_FNX_QSA_FP8KV=1 \
    -e ARC2_FNX_PER_LAYER_EXPERTS=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e HF_HUB_OFFLINE=1 \
    --entrypoint bash $IMG_S -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl $R/arc2_fnx_dptp_entry-*.whl && \
    exec python3 -m vllm.entrypoints.openai.api_server --model $PR --tokenizer $PR --served-model-name fnx --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend mp --language-model-only --max-model-len 98304 \
    --max-num-seqs ${LANES:-64} --max-num-batched-tokens 8192 --gpu-memory-utilization ${UTIL:-0.88} --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-cache-dtype float32 --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
    --cpu-offload-gb 0 --engram-config '{\"cpu_offload\": true}' --enable-sleep-mode \
    --worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync" >/dev/null
  local t0; t0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
    if [ $(( $(date +%s) - t0 )) -gt 2700 ] || ! sudo -n docker ps -q -f name=$CS | grep -q .; then
      sudo -n docker logs $CS > $A/runs/b300_server_fail.log 2>&1; echo "$(ct) server failed (log $A/runs/b300_server_fail.log)" | tee -a $LOG; return 1; fi; done
  echo "$(ct) server ready $(( $(date +%s) - t0 )) s" | tee -a $LOG
}

TR="sudo -n docker run --rm --name $CT --gpus device=$GPU --ipc=host --network host -v $A:$A -v $R:$R:ro -w $R/src \
  -e PYTHONPATH=$R/src -e PYTHONDONTWRITEBYTECODE=1 -e FLA_FLASH_QLA=0 -e FN_RL_EXACT_PIN=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 --entrypoint bash $IMG_T -c"

if [ "$MODE" = stop ]; then
  latest > $STOPF; echo "$(ct) stop requested at step $(latest): the run loop stops after the next saved step" | tee -a $LOG; exit 0
fi

if [ "$MODE" = smoke ]; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader -i $GPU | tee -a $LOG
  build_image || { echo "$(ct) SMOKE FAIL: trainer image build" | tee -a $LOG; exit 1; }
  # arch (10-30, GB300 = aarch64 + sm_103): the images carry generic sm_100 SASS (torch, vLLM's marlin MoE), which sm_103 runs
  $TR "python3 -c \"import platform, torch, triton; print('arch', platform.machine(), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'built', torch.cuda.get_arch_list(), 'device', torch.cuda.get_device_capability(0))\"" 2>&1 | tail -1 | tee -a $LOG
  # GDN: fla (native, Triton on sm_100) vs the trainer's torch_segmented reference, forward and input gradients, tiny bf16 tensors
  $TR "python3 - <<'EOF'
import torch
from scripts.router_kd import kernels as K
from transformers.models.qwen4_exp import modeling_qwen4_exp as m
torch.manual_seed(0); B, T, H, D = 1, 512, 4, 128
mk = lambda *s: torch.randn(*s, device='cuda', dtype=torch.bfloat16)
q, k, v = mk(B, T, H, D), mk(B, T, H, D), mk(B, T, H, D)
g = -torch.rand(B, T, H, device='cuda').mul(0.5).to(torch.bfloat16); beta = torch.rand(B, T, H, device='cuda').to(torch.bfloat16)
res = {}
for prof in ('native', 'torch_segmented'):
    d = K.set_profile(prof, segment_tokens=8192)
    xs = [t.clone().requires_grad_(True) for t in (q, k, v)]
    o, _ = m.torch_chunk_gated_delta_rule(*xs, g, beta, chunk_size=64, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o.float().pow(2).mean().backward()
    res[prof] = (o.float(), [x.grad.float() for x in xs]); print(prof, d['bound'])
cos = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
fo = cos(res['native'][0], res['torch_segmented'][0]); fg = min(cos(a, b) for a, b in zip(res['native'][1], res['torch_segmented'][1]))
print(f'GDN fla vs torch_segmented: forward cos {fo:.5f}, min grad cos {fg:.5f}')
assert fo > 0.999 and fg > 0.99, 'GDN mismatch on this GPU'
print('GDN OK')
EOF" 2>&1 | tail -6 | tee -a $LOG
  [ ${PIPESTATUS[0]} = 0 ] || { echo "$(ct) SMOKE FAIL: GDN" | tee -a $LOG; exit 1; }
  if [ ! -f $PR/PRUNE_RECEIPT.json ]; then
    echo "$(ct) SMOKE PARTIAL: GDN OK; keep192 prune not at $PR yet, copy it (31 GB) and rerun smoke for the serve test" | tee -a $LOG; exit 0; fi
  serve || { echo "$(ct) SMOKE FAIL: serve" | tee -a $LOG; exit 1; }
  out=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"fnx","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":8192,"temperature":0}')
  echo "$out" | python3 -c "import json,sys; r=json.load(sys.stdin); c=r['choices'][0]['message']; print('reply:', (c.get('content') or '').strip()[:80], '| tokens', r['usage']['completion_tokens'])" 2>&1 | tee -a $LOG
  cleanup
  echo "$out" | grep -q 391 && { echo "$(ct) SMOKE OK (GDN + serve)" | tee -a $LOG; exit 0; }
  echo "$(ct) SMOKE FAIL: serve reply wrong or missing" | tee -a $LOG; exit 1
fi

[ "$MODE" = run ] || { echo "mode must be smoke, run or stop"; exit 2; }
rm -f $STOPF; build_image || exit 1
[ -n "$(latest)" ] || { echo "$(ct) no adapter_step in $RLOUT: run b300_transfer.sh final first" | tee -a $LOG; exit 1; }
trap cleanup EXIT
CHK="pip install -q --target /tmp/tf518 transformers==5.18.0 --no-deps && PYTHONPATH=/tmp/tf518:$R/src python3 -u $R/rl_check.py \
  --base http://127.0.0.1:$PORT --hybrid $HY --mask $R/masks/$MASKN.json --src $R/src \
  --challenges $R/arc-agi-2_evaluation_challenges.json --template $R/arcprize_system_prompt.txt --tasks ${CHECK_TASKS:-135a2760,136b0064}"
for i in $(seq ${ATTEMPTS:-1000}); do
  K0=$(latest); echo "$(ct) attempt $i: resuming from step $K0" | tee -a $LOG
  serve || { sleep 60; continue; }
  if [ "${SKIPCHECK:-0}" != 1 ]; then   # once per host: the GH200's pass does not carry over to sm_100 kernels
    $TR "$CHK --tolerant --out $A/runs/b300_rl_check --sync-dir $A/runs/b300_sync_check" > $A/runs/b300_rl_check.log 2>&1
    python3 -c "import json,sys; p=json.load(open('$A/runs/b300_rl_check/rl_check.json'))['pass']; print(p); sys.exit(0 if all(p.values()) else 1)" >> $LOG 2>&1 \
      || { echo "$(ct) tolerant rl_check FAILED on the B300: no RL (log $A/runs/b300_rl_check.log)" | tee -a $LOG; exit 2; }
    echo "$(ct) rl_check passed" | tee -a $LOG; SKIPCHECK=1
  fi
  $TR "pip install -q --target /tmp/tf518 transformers==5.18.0 --no-deps && PYTHONPATH=/tmp/tf518:$R/src python3 -u -m scripts.router_kd.fn_rl \
    --config $HY --dense $HY --experts dense --device cuda --no-vision --kernels torch_segmented --segment-tokens 8192 --mask $R/masks/$MASKN.json \
    --server http://127.0.0.1:$PORT --challenges $R/arc-agi-2_evaluation_challenges.json --solutions $R/arc-agi-2_evaluation_solutions.json \
    --outputs $R/pool.json --extra-challenges $R/synth_pool_20261025_challenges.json --extra-solutions $R/synth_pool_20261025_solutions.json \
    --holdout $R/holdout.json --template $R/arcprize_system_prompt.txt --direct-arm $R/direct_arm.py \
    --out $RLOUT --steps ${STEPS:-200} --save-every 1 --tasks-per-step ${TPS:-8} --n 8 --max-tokens 65536 --pg-tokens headtail --pg-max-tokens 12288 \
    --pg-head-tokens 4096 --len-soft-start ${LENSOFT:-32768} --len-penalty 0.5 --cap-penalty ${CAPPEN:-0.5} --train-groups mixed --reward-mode correct_len \
    --early-stop-step 0 --paired-stop-step 0 --sampler weighted --zero-var-cooldown 3 --base-rates $R/base_rates.json \
    --max-window 16384 --lr ${LR:-5e-6} --sync-path $A/runs/b300_sync/merged.safetensors" >> $A/runs/b300_fn_rl.log 2>&1 &
  TP=$!; stopped=0
  while kill -0 $TP 2>/dev/null; do
    k=$(latest)
    if [ -f $STOPF ] && [ "$k" -gt "$(cat $STOPF 2>/dev/null || echo 0)" ] && stable $k; then
      sudo -n docker rm -f $CT >/dev/null 2>&1; stopped=1; echo "$(ct) stopped at the step boundary; last saved step $k" | tee -a $LOG; break; fi
    sleep 30; done
  wait $TP; rc=$?; cleanup
  [ $stopped = 1 ] || [ -f $STOPF ] && break
  echo "$(ct) fn_rl ended rc=$rc at step $(latest) without a stop; relaunching" | tee -a $LOG; sleep 30
done
echo "$(ct) run loop done at step $(latest)" | tee -a $LOG
