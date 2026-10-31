#!/bin/bash
# GB300 kit engine (2026-10-30): keep192 Flash-Next RL continuation, one GPU.  Modes:
#   bash kit.sh setup   # build the trainer image, download the base model (public HF repo, ~121 GB), prune it to keep192 (~31 GB),
#                       # then the smoke check (arch + GDN parity + one served request); ends with "SETUP PASS" or "SETUP FAIL"
#   bash kit.sh smoke   # the smoke check alone
#   bash kit.sh run LINE GPU [K=V ...]  # one RL line on one GPU: work/runs/LINE/rl (seeded from the bundled adapter_stepN on first
#                       # use, resumed from its own last step after any interruption); tolerant rl_check gate once per line, then
#                       # open-ended RL with crash relaunch.  K=V overrides: SEED TPS LANES LR CAPPEN LENSOFT PGHEAD PGMAX PASSK RTEMP COOLDOWN COOLDOWN_ON CHUNK SEGTOK MODEL EXTRA
#   bash kit.sh stop [LINE|all]          # stop cleanly after the next saved step
#   bash kit.sh eval LINE STEP [GPU] [MODEL=k256]  # x3 holdout judge on one saved step (STEP 0 = the base model; GPU default 7)
#   bash kit.sh serve LINE GPU [LANES=320] [MODEL=k256]  # a bare RL server for lane_sweep.py (no trainer); docker rm -f to stop
#   bash kit.sh gen LINE GPU [LANES=320] [MODEL=k192] [SEED=n] [MAXTOK=65536] [MAXREADY=n]  # async RL (10-31): a server + fn_rl_gen.py
#                       # writing finished groups to work/queue/ready and loading each newly published version in flight; crash relaunch
#   bash kit.sh run LINE GPU ASYNC=1 DP=N DPRANK=r AG=8 [STALE=4] ...  # an async trainer rank: no server, claims groups from work/queue
#   bash kit.sh pack    # out/return_<time>.tar: every line's new adapter_stepK (no optimizers) + each line's latest optimizer + rl_log
#                       # + logs, and summary.tsv (line, step, solved, capped, mean_len, t_rollout, t_train)
# Derived from flashnext_vllm/jobs/gh200_fnrl/q71_b300.sh (the GH200 launcher minus scheduling); env: GPU (default 0), DOCKER
# (default "docker"; e.g. DOCKER="sudo docker"), WORK (models/runs, default ./work), HF_TOKEN (optional), PER_LINE_GB (run_all.sh).
set -u
MODE=${1:?setup|smoke|run|stop|pack}
KIT=$(cd "$(dirname "$0")" && pwd); A=${WORK:-$KIT/work}; R=$KIT/staged; DOCKER=${DOCKER:-docker}
BASE=$A/runs/fnrl_k192_from33_20261030/rl   # the bundled checkpoint (read-only; every line starts from a copy)
if [ "$MODE" = run ]; then
  LINE=${2:?run LINE GPU [K=V ...]}; GPU=${3:?run LINE GPU [K=V ...]}; shift 3
  for kv in "$@"; do case $kv in SEED=*|TPS=*|LANES=*|LR=*|CAPPEN=*|LENSOFT=*|EXTRA=*|PGHEAD=*|PGMAX=*|PASSK=*|RTEMP=*|MODEL=*|COOLDOWN=*|COOLDOWN_ON=*|CHUNK=*|SEGTOK=*|DP=*|DPRANK=*|DPTIMEOUT=*|AUTOTUNE=*|CKPT=*|ASYNC=*|AG=*|STALE=*|STEPS=*|SKIP=*) export "$kv";; *) echo "unknown override $kv"; exit 2;; esac; done
elif [ "$MODE" = gen ]; then   # gen LINE GPU [K=V]: async answer generator (server + fn_rl_gen.py)
  LINE=${2:?gen LINE GPU}; GPU=${3:?gen LINE GPU}; shift 3
  for kv in "$@"; do case $kv in LANES=*|MODEL=*|UTIL=*|SEED=*|MAXTOK=*|MAXREADY=*|RTEMP=*|EXTRA=*|SKIP=*) export "$kv";; *) echo "unknown override $kv"; exit 2;; esac; done
elif [ "$MODE" = serve ]; then   # serve LINE GPU [LANES=n] [MODEL=k192|k256] [UTIL=x]: a bare RL server (no trainer), e.g. for lane_sweep.py
  LINE=${2:?serve LINE GPU}; GPU=${3:?serve LINE GPU}; shift 3
  for kv in "$@"; do case $kv in LANES=*|MODEL=*|UTIL=*) export "$kv";; *) echo "unknown override $kv"; exit 2;; esac; done
elif [ "$MODE" = eval ]; then   # eval LINE STEP [GPU] [MODEL=k192|k256]: the x3 holdout judge on one saved step (STEP 0 = the base model)
  LINE=${2:?eval LINE STEP [GPU]}; STEP=${3:?eval LINE STEP [GPU]}; GPU=${4:-7}; shift $(( $# < 4 ? $# : 4 ))
  for kv in "$@"; do case $kv in MODEL=*|EOS=*|UTIL=*|LANES=*) export "$kv";; *) echo "unknown override $kv"; exit 2;; esac; done
else LINE=${LINE:-smoke}; GPU=${GPU:-0}; fi
RLOUT=$A/runs/$LINE/rl; STOPF=$RLOUT/STOP; LOG=$A/runs/$LINE/kit.txt; [ "$MODE" = eval ] || mkdir -p $A/runs/$LINE
# MODEL (10-30): k192 = keep192_reapsum_tau resumed from the bundled step, no expert skipping (the RL line so far); k256 = Son's entry
# mask keep256_reap with the entry's skip-4 on the server, from a fresh zero adapter.  A line keeps the MODEL it started with.
[ -z "${MODEL:-}" ] && [ -f $RLOUT/LINE_ENV ] && MODEL=$(grep -o 'MODEL=[a-z0-9]*' $RLOUT/LINE_ENV | cut -d= -f2)
MODEL=${MODEL:-k192}
if [ -f $RLOUT/LINE_ENV ] && grep -q MODEL= $RLOUT/LINE_ENV && ! grep -q "MODEL=$MODEL " $RLOUT/LINE_ENV; then echo "$LINE was started with $(grep -o 'MODEL=[a-z0-9]*' $RLOUT/LINE_ENV)"; exit 2; fi
case $MODEL in k192) MASKN=keep192_reapsum_tau; SKIPENV="";; k256) MASKN=keep256_reap; SKIPENV="-e ARC2_FNX_SKIP_EXPERTS=4 -e ARC2_FNX_SKIP_MIN_ROWS=8";;
  full) MASKN=none; SKIPENV="";;   # the unpruned hybrid (all 512 experts; eval/serve only)
  *) echo "MODEL must be k192, k256 or full"; exit 2;; esac
[ "${SKIP:-}" = 0 ] && SKIPENV=""   # SKIP=0 (10-31): keep256 without skip-4, as the r64v2 entries serve it (FNX_STACK_SKIP=0)
HY=$A/models/albucino-w4a16-fp8ple-c6af9fee; PR=$A/models/albucino-${MASKN//_/-}; [ $MODEL = full ] && PR=$HY
PORT=$((18100 + GPU)); CS=arc2-fnrl-serve-$LINE; CT=arc2-fnrl-train-$LINE; [ "$MODE" = eval ] && { CS=arc2-eval-serve-$GPU; CT=arc2-eval-none-$GPU; }; [ "$MODE" = serve ] && CT=arc2-serve-none-$GPU   # eval never touches a line's trainer
IMG_S=vllm/vllm-openai:v0.30.0; IMG_T=arc/moeprune-train:v1
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
cleanup() { $DOCKER rm -f $CS $CT >/dev/null 2>&1; }
latest() { ls -d $RLOUT/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
stable() { local f=$RLOUT/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
mkdir -p $A/runs

build_image() {   # router_kd/gh200/Dockerfile, inline so the staged dir is all the B300 needs
  $DOCKER image inspect $IMG_T >/dev/null 2>&1 && return 0
  local d; d=$(mktemp -d); cat > $d/Dockerfile <<'EOF'
FROM vllm/vllm-openai:v0.30.0
RUN pip install --no-cache-dir --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 \
 && pip install --no-cache-dir transformers==5.18.0 \
 && python3 -c "import fla, torch, transformers, triton; from transformers.models.qwen4_exp import modeling_qwen4_exp; print('fla', fla.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__)" \
 && python3 -c "import importlib.util as u; assert u.find_spec('flash_qla') is None, 'flash_qla present: set FLA_FLASH_QLA=0'"
ENTRYPOINT []
EOF
  $DOCKER build -t $IMG_T $d
}

serve() {
  cleanup
  $DOCKER run -d --name $CS --gpus "device=$GPU" --ipc=host --network host -v $A:$A -v $R:$R:ro \
    -e VLLM_SERVER_DEV_MODE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e OMP_NUM_THREADS=4 -e ARC2_FNX_LOAD_DIAG=1 -e ARC2_FNX_QSA_FP8KV=1 \
    -e ARC2_FNX_PER_LAYER_EXPERTS=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e HF_HUB_OFFLINE=1 $SKIPENV \
    --entrypoint bash $IMG_S -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl $R/arc2_fnx_dptp_entry-*.whl && \
    exec python3 -m vllm.entrypoints.openai.api_server --model $PR --tokenizer $PR --served-model-name fnx --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend mp --language-model-only --max-model-len 98304 \
    --max-num-seqs ${LANES:-64} --max-num-batched-tokens 8192 --gpu-memory-utilization ${UTIL:-0.88} --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-cache-dtype float32 --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
    --cpu-offload-gb 0 --engram-config '{\"cpu_offload\": true}' --enable-sleep-mode \
    --worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync" >/dev/null
  local t0; t0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
    if [ $(( $(date +%s) - t0 )) -gt 2700 ] || ! $DOCKER ps -q -f name=$CS | grep -q .; then
      $DOCKER logs $CS > $A/runs/$LINE/server_fail.log 2>&1; echo "$(ct) server failed (log $A/runs/$LINE/server_fail.log)" | tee -a $LOG; return 1; fi; done
  echo "$(ct) server ready $(( $(date +%s) - t0 )) s" | tee -a $LOG
}

# trainer CPU threads (10-31 B300: 7 trainers x ~180 default OpenMP threads spun in libgomp at load 690 on 240 CPUs, 0 % GPU for 30 min):
# a share of the host's CPUs per line, passive waits
TT=${TRAIN_THREADS:-$(( $(nproc) / ${NLINES:-8} ))}; [ $TT -lt 4 ] && TT=4; [ $TT -gt 32 ] && TT=32
TR="$DOCKER run --rm --name $CT --gpus device=$GPU --ipc=host --network host -v $A:$A -v $R:$R:ro -w $R/src \
  -e OMP_NUM_THREADS=$TT -e OMP_WAIT_POLICY=PASSIVE -e MKL_NUM_THREADS=$TT \
  -e PYTHONPATH=$R/src -e PYTHONDONTWRITEBYTECODE=1 -e FLA_FLASH_QLA=0 -e FN_RL_EXACT_PIN=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 --entrypoint bash $IMG_T -c"

if [ "$MODE" = pack ]; then
  t=$(date +%m%d_%H%M); o=$KIT/out/return_$t; mkdir -p $o; base=$(cat $KIT/BASE_STEP)
  printf 'line\tstep\tsolved\tcapped\tmean_len\tpass2\tdistinct_grids\tt_rollout\tt_train\tgrad_tok_s\tautotune_incumbent\n' > $o/summary.tsv
  for L in $(ls $A/runs); do r=$A/runs/$L/rl; [ -s $r/rl_log.jsonl ] && [ $L != smoke ] || continue; mkdir -p $o/$L   # -s: a fresh k256 line has no step yet
    base=$(cat $r/BASE_STEP 2>/dev/null || cat $KIT/BASE_STEP)
    dpr=$(grep -o 'DPRANK=[0-9]*' $r/LINE_ENV 2>/dev/null | cut -d= -f2); dpw=$(grep -o ' DP=[0-9]*' $r/LINE_ENV 2>/dev/null | cut -d= -f2)
    for d in $(ls -d $r/adapter_step* | sort -V); do k=${d##*step}; [ "$k" -gt "$base" ] || continue
      mkdir -p $o/$L/adapter_step$k
      if [ "${dpw:-1}" -gt 1 ] && [ "${dpr:-0}" != 0 ]; then cp $d/groups.jsonl $o/$L/adapter_step$k/ 2>/dev/null   # DP rank > 0: = rank 0's adapter
      else cp $d/adapter.safetensors $d/adapter.json $d/groups.jsonl $o/$L/adapter_step$k/ 2>/dev/null; fi; done
    k=$(tail -1 $r/rl_log.jsonl | python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["step"])')
    [ "$k" -gt "$base" ] && { [ "${dpw:-1}" -gt 1 ] && [ "${dpr:-0}" != 0 ] || cp $r/adapter_step$k/optimizer.pt $o/$L/adapter_step$k/; }
    cp $r/rl_log.jsonl $r/autotune_state.json $r/LINE_ENV $A/runs/$L/kit.txt $o/$L/ 2>/dev/null; gzip -c $A/runs/$L/fn_rl.log > $o/$L/fn_rl.log.gz 2>/dev/null
    python3 - $L $r/rl_log.jsonl $r/autotune_state.json $base >> $o/summary.tsv <<'PY'
import json, sys
L, lp, ap, base = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
try: inc = json.load(open(ap)).get("incumbent")
except Exception: inc = None
for x in open(lp):
    r = json.loads(x)
    if r["step"] > base:
        o = r.get("outcomes", {})
        print("\t".join(map(str, [L, r["step"], round(o.get("solved", 0), 3), round(o.get("capped", 0), 3), round(r.get("mean_len", 0)),
                                    r.get("diversity", {}).get("pass2"), r.get("diversity", {}).get("distinct_grids"), r.get("t_rollout"), r.get("t_train"), r.get("grad_tok_s"), json.dumps(inc)])))
PY
  done
  tar -C $KIT/out -cf $o.tar return_$t && rm -rf $o; echo "$(ct) packed $o.tar ($(du -h $o.tar | cut -f1))"; tar -xOf $o.tar return_$t/summary.tsv | column -t; exit 0
fi

if [ "$MODE" = setup ]; then
  command -v nvidia-smi >/dev/null && $DOCKER info >/dev/null 2>&1 || { echo "SETUP FAIL: need nvidia-smi and a working '$DOCKER' (set DOCKER=\"sudo docker\")"; exit 1; }
  echo "$(ct) setup: $(uname -m), $(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader -i $GPU)" | tee -a $LOG
  df -h $A | tail -1 | tee -a $LOG   # needs ~200 GB free: 121 GB base + 31 GB prune + runs
  $DOCKER image inspect $IMG_S >/dev/null 2>&1 || $DOCKER pull $IMG_S >> $LOG 2>&1 || { echo "SETUP FAIL: docker pull $IMG_S"; exit 1; }   # loaded images are used as they are
  build_image >> $LOG 2>&1 || { echo "SETUP FAIL: trainer image build (log $LOG)"; exit 1; }
  mkdir -p $A/models
  if [ ! -f $HY/.complete ]; then   # public repo; HF_TOKEN only if set (rate limits)
    echo "$(ct) downloading albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE @ c6af9fee (~121 GB)" | tee -a $LOG
    $DOCKER run --rm --network host -v $A/models:$A/models ${HF_TOKEN:+-e HF_TOKEN} -e HF_HUB_ENABLE_HF_TRANSFER=0 --entrypoint python3 $IMG_S -c "
from huggingface_hub import snapshot_download
snapshot_download('albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE', revision='c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da', local_dir='$HY',
                  allow_patterns=['*.safetensors', '*.json', '*.jinja', '*.txt'], max_workers=16)" >> $LOG 2>&1 && touch $HY/.complete \
      || { echo "SETUP FAIL: model download (log $LOG; rerun setup to resume)"; exit 1; }
  fi
  for mk in keep192_reapsum_tau:PRUNE_RECEIPT_gh200.json keep256_reap:PRUNE_RECEIPT_k256_gh200.json; do   # both models, ~1 min each (CPU)
  M_=${mk%%:*}; RC=${mk#*:}; P_=$A/models/albucino-${M_//_/-}
  if [ ! -f $P_/PRUNE_RECEIPT.json ]; then   # the GH200 prune's receipt is in staged/ to compare against
    $DOCKER run --rm -v $A/models:$A/models -v $R:$R:ro --entrypoint python3 $IMG_S $R/prune_experts.py $HY $R/masks/$M_.json $P_ --allow-uneven >> $LOG 2>&1 \
      || { echo "SETUP FAIL: prune $M_ (log $LOG)"; exit 1; }
  fi
  python3 - $P_/PRUNE_RECEIPT.json $R/$RC <<'PY' | tee -a $LOG || { echo "SETUP FAIL: prune $M_ differs from the GH200's"; exit 1; }
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
ok = a["mask_sha256"] == b["mask_sha256"] and a["per_layer"] == b["per_layer"] and a["weights_bytes"] == b["weights_bytes"]
print(f"prune {a['mask'].rsplit('/', 1)[-1]} matches the GH200's" if ok else f"prune MISMATCH: {a['weights_bytes']} vs {b['weights_bytes']} bytes"); sys.exit(0 if ok else 1)
PY
  done
  bash $KIT/kit.sh smoke | tail -3; grep -q "SMOKE OK" <(tail -3 $LOG) && echo "SETUP PASS" || { echo "SETUP FAIL: smoke (log $LOG)"; exit 1; }
  exit 0
fi

if [ "$MODE" = stop ]; then
  W=${2:-all}; for L in $(ls $A/runs); do [ "$W" = all ] || [ "$W" = $L ] || continue; r=$A/runs/$L/rl; [ -d $r ] && [ $L != smoke ] || continue
    k=$(ls -d $r/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1); echo $k > $r/STOP
    echo "$(ct) $L: stop requested at step $k; it stops after the next saved step" | tee -a $A/runs/$L/kit.txt; done; exit 0
fi

if [ "$MODE" = smoke ]; then
  # host resources for run_all.sh: CPUs, RAM, every GPU's memory (a GH200 line held ~270 GB host RAM: vLLM sleep + PLE/engram
  # offload + the trainer's offloader; the trainer used ~1 CPU core)
  echo "$(ct) host: $(uname -m), $(nproc) CPUs, RAM $(awk '/MemTotal/{t=$2}/MemAvailable/{v=$2}END{printf "%.0f GB total, %.0f GB available", t/1e6, v/1e6}' /proc/meminfo)" | tee -a $LOG
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used --format=csv,noheader | tee -a $LOG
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
  # usable KV tokens on this GPU (vLLM's own figure) vs what the lanes need at the 64k cap; the GH200 (96 GB) had 3.32M tokens
  kv=$($DOCKER logs $CS 2>&1 | grep -o "GPU KV cache size: [0-9,]* tokens" | tail -1 | grep -o "[0-9,]*" | tr -d ,)
  for ln in 64 96 128; do echo "$(ct) KV: ${kv:-?} tokens; $ln lanes x 64k = $((ln * 65536)) -> $( [ -n "$kv" ] && [ $kv -ge $((ln * 65536)) ] && echo fits || echo "preempts near the cap" )"; done | tee -a $LOG
  out=$(curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"fnx","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":8192,"temperature":0}')
  echo "$out" | python3 -c "import json,sys; r=json.load(sys.stdin); c=r['choices'][0]['message']; print('reply:', (c.get('content') or '').strip()[:80], '| tokens', r['usage']['completion_tokens'])" 2>&1 | tee -a $LOG
  cleanup
  echo "$out" | grep -q 391 && { echo "$(ct) SMOKE OK (GDN + serve)" | tee -a $LOG; exit 0; }
  echo "$(ct) SMOKE FAIL: serve reply wrong or missing" | tee -a $LOG; exit 1
fi

Q=$A/queue   # async RL queue shared by every generator and trainer rank on this host
if [ "$MODE" = gen ]; then
  [ -f $PR/PRUNE_RECEIPT.json ] || { echo "$PR is not pruned (run setup.sh)"; exit 1; }
  P=$A/runs/$LINE/run.pid; [ -f $P ] && [ "$(cat $P)" != $$ ] && kill -0 $(cat $P) 2>/dev/null && { echo "$LINE is already running (pid $(cat $P))"; exit 1; }
  echo $$ > $P; echo $GPU > $A/runs/$LINE/GPU; mkdir -p $Q; rm -f $Q/STOP_GEN; build_image || exit 1
  EXP=; [ -n "${EXTRA:-}" ] && EXP=_$EXTRA
  POOL=$R/pool$EXP.json; XC=$R/synth_pool${EXP:-_20261025}_challenges.json; XS=$R/synth_pool${EXP:-_20261025}_solutions.json; BR=$R/base_rates$EXP.json
  CG=arc2-fnrl-gen-$LINE; trap "cleanup; $DOCKER rm -f $CG >/dev/null 2>&1" EXIT
  export LANES=${LANES:-320}
  echo "$(ct) gen $LINE on GPU $GPU: $MODEL, $LANES lanes, cap ${MAXTOK:-65536}, seed ${SEED:-7100}" | tee -a $LOG
  for i in $(seq ${ATTEMPTS:-1000}); do
    serve || { sleep 60; continue; }
    $DOCKER rm -f $CG >/dev/null 2>&1
    $DOCKER run --rm --name $CG --network host -v $A:$A -v $R:$R:ro -w $R/src -e PYTHONPATH=$R/src -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
      --entrypoint python3 $IMG_T -u -m scripts.router_kd.fn_rl_gen --server http://127.0.0.1:$PORT --queue $Q \
      --challenges $R/arc-agi-2_evaluation_challenges.json --solutions $R/arc-agi-2_evaluation_solutions.json --outputs $POOL \
      --extra-challenges $XC --extra-solutions $XS --holdout $R/holdout.json --base-rates $BR --template $R/arcprize_system_prompt.txt \
      --direct-arm $R/direct_arm.py --n 8 --lanes $LANES --max-tokens ${MAXTOK:-65536} --temperature ${RTEMP:-1.0} --seed ${SEED:-7100} \
      --max-ready ${MAXREADY:-0} --stop-file $Q/STOP_GEN >> $A/runs/$LINE/gen.log 2>&1
    rc=$?; [ -f $Q/STOP_GEN ] && break
    echo "$(ct) fn_rl_gen ended rc=$rc without a stop; relaunching" | tee -a $LOG; cleanup; sleep 30
  done
  echo "$(ct) gen $LINE done" | tee -a $LOG; exit 0
fi

if [ "$MODE" = serve ]; then
  [ -f $PR/PRUNE_RECEIPT.json ] || { echo "$PR is not pruned (run setup.sh)"; exit 1; }
  serve || exit 1
  kv=$($DOCKER logs $CS 2>&1 | grep -o "GPU KV cache size: [0-9,]* tokens" | tail -1)
  echo "$(ct) $MODEL server up on GPU $GPU, port $PORT, ${LANES:-64} lanes, $kv; stop with: $DOCKER rm -f $CS" | tee -a $LOG; exit 0
fi

if [ "$MODE" = eval ]; then
  # x3 holdout judge (10-30, the box's x3h28): the 47 holdout outputs, Son's finish scheduler (h_variants_h2h_a.json), T 0.6, top_p 1.0,
  # 64k cap, 98k context, seed 20261030, on the RL server stack with this line's MODEL settings; the adapter is merged into a dense
  # overlay (merge_lora_overlay.py) and loaded with arc_load as the RL sync does. Writes $O/records.jsonl and $O/summary.json.
  O=$A/evals/${LINE}_s$STEP; mkdir -p $O; LOG=$O/eval.txt
  echo "$(ct) eval $LINE step $STEP on GPU $GPU ($MODEL $MASKN)" | tee -a $LOG
  [ -f $PR/PRUNE_RECEIPT.json ] || [ $MODEL = full ] || { echo "$(ct) $PR is not pruned (run setup.sh)" | tee -a $LOG; exit 1; }
  OV=
  if [ "$STEP" != 0 ]; then
    AD=$RLOUT/adapter_step$STEP; [ -f $AD/adapter.safetensors ] || { echo "$(ct) no $AD" | tee -a $LOG; exit 1; }
    OV=$O/merged.safetensors
    [ -f $OV ] || $DOCKER run --rm -v $A:$A -v $R:$R:ro --entrypoint python3 $IMG_T $R/merge_lora_overlay.py $HY $AD $OV.tmp >> $LOG 2>&1 \
      && mv $OV.tmp $OV || { [ -f $OV ] || { echo "$(ct) merge failed" | tee -a $LOG; exit 1; }; }
  fi
  LANES=${LANES:-64} serve || exit 1
  trap cleanup EXIT
  echo "$(ct) judge server: $($DOCKER logs $CS 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens, Maximum concurrency[^.]*' | tail -1); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)" | tee -a $LOG
  if [ -n "$OV" ]; then
    r=$(curl -s -X POST http://127.0.0.1:$PORT/collective_rpc -H 'Content-Type: application/json' -d "{\"method\": \"arc_load\", \"args\": [\"$OV\"]}")
    echo "$(ct) arc_load: ${r:0:200}" | tee -a $LOG; echo "$r" | grep -q tensors || { echo "$(ct) overlay load failed" | tee -a $LOG; exit 1; }
  fi
  VA=$(python3 -c "import json; print(' '.join(str(x) for x in json.load(open('$R/h_variants_h2h_a.json'))[0]['args']))")
  # EOS=-3 (10-31): client-side logit bias on <|im_end|>/<|endoftext|> on every request (as h_variants_h2h_a_eos3.json)
  [ -n "${EOS:-}" ] && VA="$VA --logit-bias-ids $R/h_eos_bias_ids.json --logit-bias $EOS" && O=${O}_eos${EOS#-} && mkdir -p $O && LOG=$O/eval.txt
  $DOCKER run --rm --network host -v $A:$A -v $R:$R:ro --entrypoint python3 $IMG_T -u $R/direct_arm_ens.py \
    --challenges $R/arc-agi-2_evaluation_challenges.json --targets $R/h_targets_holdout28.json --out $O/direct --base-url http://127.0.0.1:$PORT \
    --model fnx --concurrency 47 --chain-tests --seed-base 20261030 --template $R/h_r64_base.txt --deadline-seconds 25200 $VA >> $LOG 2>&1
  python3 - $O/direct/records.jsonl $R/arc-agi-2_evaluation_solutions.json $R/h_targets_holdout28.json $O/summary.json $LINE $STEP $MODEL <<'PY' | tee -a $LOG
import collections, json, sys
from pathlib import Path
rp, sp, tp, op, line, step, model = sys.argv[1:8]
sol, tg = json.load(open(sp)), [tuple(t) for t in json.load(open(tp))]
R = [json.loads(l) for l in open(rp) if l.strip()]
budgets = [2.5, 3.0, 4.0, 5.0, 6.0]
cum, slots, curve, bi = 0.0, collections.defaultdict(list), {}, 0
def two():   # the first two distinct grids per output, in completion order (the budget replay of docs/experiments 10-30)
    return sum(1 for k, g in slots.items() if sol[k[0]][k[1]] in g[:2])
for r in R:
    cum += (r.get("usage") or {}).get("completion_tokens", 0) / 1e6
    while bi < len(budgets) and cum > budgets[bi]:
        curve[f"{budgets[bi]}M"] = two(); bi += 1
    k, g = (r["task"], r["test_index"]), r.get("grid")
    if g is not None and g not in slots[k]:
        slots[k].append(g)
while bi < len(budgets):
    curve[f"{budgets[bi]}M"] = two(); bi += 1
by = collections.defaultdict(list)
for r in R:
    by[(r["task"], r["test_index"])].append(r)
first = any_ = 0
for k, rs in by.items():   # as x3_breakdown.py: first record by (attempt, chain_step); "score_x3" = any record correct
    rs.sort(key=lambda r: (r["attempt"], r.get("chain_step", 0)))
    first += rs[0].get("grid") == sol[k[0]][k[1]]
    any_ += any(r.get("grid") == sol[k[0]][k[1]] for r in rs)
sub = Path(rp).parent / "submission.json"
subm = None
if sub.exists():   # the harness's own attempt_1 / attempt_2 per test input (what Kaggle would score)
    S = json.load(open(sub))
    subm = sum(1 for t, j in tg if t in S and j < len(S[t]) and sol[t][j] in (S[t][j].get("attempt_1"), S[t][j].get("attempt_2")))
out = {"line": line, "step": int(step), "model": model, "score_x3": any_, "submission_2att": subm, "first_two_grids": two(), "of": len(tg),
       "first_pass": first, "tokens_M": round(cum, 2), "at_budget": curve, "records": len(R)}
json.dump(out, open(op, "w"), indent=1)
print(json.dumps(out))
PY
  cp $O/direct/records.jsonl $O/records.jsonl 2>/dev/null; exit 0
fi

[ "$MODE" = run ] || { echo "mode must be setup, smoke, run, stop or pack"; exit 2; }
P=$A/runs/$LINE/run.pid; [ -f $P ] && [ "$(cat $P)" != $$ ] && kill -0 $(cat $P) 2>/dev/null && { echo "$LINE is already running (pid $(cat $P))"; exit 1; }
echo $$ > $P; echo $GPU > $A/runs/$LINE/GPU   # run_all.sh reads these to skip running lines and their GPUs
rm -f $STOPF; build_image || exit 1
if [ -z "$(latest)" ] && [ $MODEL = k192 ]; then   # first use of a k192 line: copy the bundled step (adapter + optimizer + every
  # groups.jsonl + rl_log); no autotune_state.json, so autotune re-tunes from the candidates on this GPU (GH200 incumbent = fallback)
  mkdir -p $RLOUT; cp -r $BASE/adapter_step* $RLOUT/; cp $BASE/rl_log.jsonl $RLOUT/; cp $KIT/BASE_STEP $RLOUT/BASE_STEP
  echo "$(ct) $LINE: seeded from bundled step $(latest)" | tee -a $LOG
fi
if [ -z "$(latest)" ] && [ $MODEL = k256 ]; then mkdir -p $RLOUT; echo 0 > $RLOUT/BASE_STEP; echo "$(ct) $LINE: keep256_reap from a fresh adapter" | tee -a $LOG; fi
[ -n "$(latest)" ] || [ $MODEL = k256 ] || { echo "$(ct) no adapter_step in $RLOUT: the kit checkpoint is missing" | tee -a $LOG; exit 1; }
EXP=; [ -n "${EXTRA:-}" ] && EXP=_$EXTRA   # EXTRA=x uses pool$EXP.json, synth_pool$EXP_*.json, base_rates$EXP.json (the extended pool line)
POOL=$R/pool$EXP.json; XC=$R/synth_pool${EXP:-_20261025}_challenges.json; XS=$R/synth_pool${EXP:-_20261025}_solutions.json; BR=$R/base_rates$EXP.json
for f in $POOL $XC $XS $BR; do [ -f $f ] || { echo "$(ct) $LINE: missing $f" | tee -a $LOG; exit 1; }; done
echo "LINE=$LINE MODEL=$MODEL GPU=$GPU SEED=${SEED:-20261026} TPS=${TPS:-8} LANES=${LANES:-64} LR=${LR:-5e-6} CAPPEN=${CAPPEN:-0.5} LENSOFT=${LENSOFT:-32768} PGHEAD=${PGHEAD:-4096} PGMAX=${PGMAX:-12288} PASSK=${PASSK:-0} RTEMP=${RTEMP:-1.0} COOLDOWN=${COOLDOWN:-1000} COOLDOWN_ON=${COOLDOWN_ON:-correct} CHUNK=${CHUNK:-8192} SEGTOK=${SEGTOK:-8192} DP=${DP:-1} DPRANK=${DPRANK:-$GPU} AUTOTUNE=${AUTOTUNE:-1} CKPT=${CKPT:-1} EXTRA=${EXTRA:-}" > $RLOUT/LINE_ENV
cat $RLOUT/LINE_ENV >> $LOG
# data parallel (10-31, Jack: one adapter on all GPUs): DP=N ranks D0..D(N-1), rank = DPRANK (default the GPU); every rank keeps its own
# server and task draws and writes its token-weighted LoRA grads to $A/dp/stepK/; all ranks apply the same summed update (fn_rl
# --dp-*); a relaunched rank rejoins from rank 0's newest step (--dp-sync-from)
DPARGS=; [ "${DP:-1}" -gt 1 ] && DPARGS="--dp-world $DP --dp-rank ${DPRANK:-$GPU} --dp-dir $A/dp --dp-sync-from $A/runs/D0/rl --dp-timeout ${DPTIMEOUT:-1800}"
k_=$(latest); [ "${DRYRUN:-0}" = 1 ] && { echo "$(ct) $LINE: DRYRUN ($MODEL $MASKN, from step ${k_:-0}, skip env [${SKIPENV}], dp [${DPARGS}], files ok, port $PORT); not starting"; exit 0; }
[ -f $PR/PRUNE_RECEIPT.json ] || { echo "$(ct) $LINE: $PR is not pruned yet (run setup.sh)" | tee -a $LOG; exit 1; }
trap cleanup EXIT
CHK="python3 -u $R/rl_check.py \
  --base http://127.0.0.1:$PORT --hybrid $HY --mask $R/masks/$MASKN.json --src $R/src \
  --challenges $R/arc-agi-2_evaluation_challenges.json --template $R/arcprize_system_prompt.txt --tasks ${CHECK_TASKS:-135a2760,136b0064}"
for i in $(seq ${ATTEMPTS:-1000}); do
  K0=$(latest); echo "$(ct) attempt $i: resuming from step $K0" | tee -a $LOG
  if [ "${ASYNC:-0}" = 1 ]; then SKIPCHECK=1   # async trainer rank: the generators own the servers (gate passed on this host 10-31)
  else serve || { sleep 60; continue; }; fi
  if [ "${SKIPCHECK:-0}" != 1 ]; then   # once per host: the GH200's pass does not carry over to new kernels
    $TR "$CHK --tolerant --out $A/runs/$LINE/rl_check --sync-dir $A/runs/$LINE/sync_check" > $A/runs/$LINE/rl_check.log 2>&1
    python3 -c "import json,sys; p=json.load(open('$A/runs/$LINE/rl_check/rl_check.json'))['pass']; print(p); sys.exit(0 if all(p.values()) else 1)" >> $LOG 2>&1 \
      || { echo "$(ct) tolerant rl_check FAILED on this GPU: no RL (log $A/runs/$LINE/rl_check.log)" | tee -a $LOG; exit 2; }
    echo "$(ct) rl_check passed" | tee -a $LOG; SKIPCHECK=1
  fi
  # autotune ON (candidates + parity gate, re-tuned on this GPU from the fallback below = the GH200 incumbent); --save-every 1000: no
  # 5.3 GB merged_stepK per step (rebuildable from the adapter with merge_lora_overlay.py)
  $TR "python3 -u -m scripts.router_kd.fn_rl \
    --config $HY --dense $HY --experts dense --device cuda --no-vision --kernels torch_segmented --segment-tokens ${SEGTOK:-8192} --chunk ${CHUNK:-8192} --mask $R/masks/$MASKN.json \
    $([ "${AUTOTUNE:-1}" = 1 ] && echo --autotune $R/autotune_candidates_20261028b.json --autotune-samples 2) \
    $DPARGS $([ "${CKPT:-1}" = 0 ] && echo --no-ckpt) \
    $([ "${ASYNC:-0}" = 1 ] && echo --async-queue $Q --async-groups ${AG:-8} --async-max-stale ${STALE:-4}) \
    --server http://127.0.0.1:$PORT --challenges $R/arc-agi-2_evaluation_challenges.json --solutions $R/arc-agi-2_evaluation_solutions.json \
    --outputs $POOL --extra-challenges $XC --extra-solutions $XS \
    --holdout $R/holdout.json --template $R/arcprize_system_prompt.txt --direct-arm $R/direct_arm.py --seed ${SEED:-20261026} \
    --out $RLOUT --steps ${STEPS:-200} --save-every 1000 --tasks-per-step ${TPS:-8} --n 8 --max-tokens 65536 --pg-tokens headtail --pg-max-tokens ${PGMAX:-12288} \
    --pg-head-tokens ${PGHEAD:-4096} --len-soft-start ${LENSOFT:-32768} --len-penalty 0.5 --cap-penalty ${CAPPEN:-0.5} --train-groups mixed --reward-mode correct_len \
    --early-stop-step 0 --paired-stop-step 0 --sampler weighted --zero-var-cooldown ${COOLDOWN:-1000} --cooldown-on ${COOLDOWN_ON:-correct} --base-rates $BR \
    --passk-reward ${PASSK:-0} --rollout-temperature ${RTEMP:-1.0} --max-window 16384 --lr ${LR:-5e-6} --sync-path $A/runs/$LINE/sync/merged.safetensors" >> $A/runs/$LINE/fn_rl.log 2>&1 &
  TP=$!; stopped=0
  while kill -0 $TP 2>/dev/null; do
    k=$(latest)
    if [ -f $STOPF ] && [ "$k" -gt "$(cat $STOPF 2>/dev/null || echo 0)" ] && stable $k; then
      $DOCKER rm -f $CT >/dev/null 2>&1; stopped=1; echo "$(ct) stopped at the step boundary; last saved step $k" | tee -a $LOG; break; fi
    sleep 30; done
  wait $TP; rc=$?; cleanup
  [ $stopped = 1 ] || [ -f $STOPF ] && break
  echo "$(ct) fn_rl ended rc=$rc at step $(latest) without a stop; relaunching" | tee -a $LOG; sleep 30
done
echo "$(ct) run loop done at step $(latest)" | tee -a $LOG
