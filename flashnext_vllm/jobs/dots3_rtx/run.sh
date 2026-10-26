#!/bin/bash
# dots3-note-prev on one RTX PRO 6000 (sm120) through vLLM 0.30 (10-26). Stock vLLM hard-wires dots3's 13 DSA layers to
# FA3 sparse MLA (sm90 only). The dots3_sm120 plugin (plugin/, entry point vllm.general_plugins) swaps that for vLLM's
# FlashInfer sparse MLA SM120 backend, the path DeepSeek-V3.2 uses on sm120. DSA KV becomes fp8_ds_mla (656 B/token),
# padded to the SWA page. Goal: dots3 accuracy panels on the $1.2/h RTX boxes instead of the shared GH200.
# Stages: env (uv venv, vllm==0.30.0, plugin) -> checks (deep_gemm import, FlashInfer sm120 sparse MLA) -> model from the
# GCS cache via signed URLs ($MODEL_NAME, default dots3-keep96-int4) -> serve -> smoke -> panel_v60 with q80's exact client
# settings (64k cap, 98k context, xhigh, chain tests, seed 20261031). The GH200 q80 keep96 bias panel is the reference.
set -u
J=/kaggle/input/job; W=/kaggle/working; V=/tmp/d3/venv; M=/tmp/d3/model; mkdir -p $W/env /tmp/d3
MODEL_NAME=${MODEL_NAME:-dots3-keep96-int4}; LANES=${LANES:-12}; PORT=8000; T0=$(date +%s); BUDGET=${BUDGET_SECONDS:-9000}
log(){ echo "{\"t\": $(( $(date +%s) - T0 )), \"event\": \"$1\"${2:+, $2}}" | tee -a $W/events.jsonl; }
{ nvidia-smi; df -h / /tmp; free -g; nproc; } > $W/env/facts.txt 2>&1
log start "\"model\": \"$MODEL_NAME\", \"lanes\": $LANES"
if [ ! -x $V/bin/python ] || [ ! -f $V/.ok ]; then
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv
  python3 -m uv venv -q --seed --python /usr/bin/python3 $V || { log env_failed; exit 11; }
  python3 -m uv pip install -q --python $V/bin/python vllm==0.30.0 wrapt > $W/env/pip.log 2>&1 || { log env_failed; tail -5 $W/env/pip.log; exit 12; }
  rm -rf /tmp/d3/plugin && cp -r $J/plugin /tmp/d3/plugin   # /kaggle/input is read-only; setuptools writes egg-info beside it
  python3 -m uv pip install -q --python $V/bin/python /tmp/d3/plugin >> $W/env/pip.log 2>&1 || { log plugin_failed; tail -5 $W/env/pip.log; exit 12; }
  # DeepGEMM (FP8 block linear post-processing at load, and the DSA indexer logits) JIT-compiles with $CUDA_HOME/bin/nvcc
  # and asserts NVCC >= 12.9; the box image's toolkit is older. pip's CUDA 13 wheels (nvcc, nvvm/cicc, runtime and CCCL
  # headers) all install into one nvidia/cu13 tree, which works as a CUDA_HOME. 13.0 matches the box driver (580, CUDA 13.0).
  python3 -m uv pip install -q --python $V/bin/python "nvidia-cuda-nvcc==13.0.*" "nvidia-nvvm==13.0.*" \
    "nvidia-cuda-runtime==13.0.*" "nvidia-cuda-cccl==13.0.*" "nvidia-cuda-crt==13.0.*" >> $W/env/pip.log 2>&1 || { log nvcc_failed; tail -5 $W/env/pip.log; exit 12; }
  touch $V/.ok
fi
SITE=$($V/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
export CUDA_HOME=$SITE/nvidia/cu13 PATH=$SITE/nvidia/cu13/bin:$PATH
# nvcc.profile searches $(TOP)/targets/x86_64-linux/include; the wheels install headers at $(TOP)/include (checked locally:
# an sm_120a cubin with cuda_fp8.h + cuda/std compiles with this layout)
mkdir -p $CUDA_HOME/targets/x86_64-linux && ln -sfn ../../include $CUDA_HOME/targets/x86_64-linux/include
# FlashInfer JIT-links its sm120 sparse MLA op with -L$CUDA_HOME/lib64 -lcudart; the runtime wheel ships only
# lib/libcudart.so.13 (no lib64/, no unversioned name)
mkdir -p $CUDA_HOME/lib64 && ln -sfn ../lib/libcudart.so.13 $CUDA_HOME/lib64/libcudart.so
log nvcc "\"version\": \"$($CUDA_HOME/bin/nvcc --version 2>&1 | grep -o 'release [0-9.]*' | head -1)\", \"cicc\": $(ls $CUDA_HOME/nvvm/bin/cicc >/dev/null 2>&1 && echo true || echo false)"
$V/bin/python - > $W/env/checks.json 2>&1 <<'PY'
import json, importlib.metadata as md
out = {"vllm": md.version("vllm")}
try:
    import vllm.third_party.deep_gemm as dg  # noqa: F401
    out["deep_gemm"] = "ok"
except Exception as e:
    out["deep_gemm"] = repr(e)[:200]
try:
    from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120
    out["flashinfer_sparse_mla_sm120"] = bool(has_flashinfer_sparse_mla_sm120())
except Exception as e:
    out["flashinfer_sparse_mla_sm120"] = repr(e)[:200]
eps = [e.name for e in md.entry_points(group="vllm.general_plugins")]
out["plugins"] = eps
import torch
out["cc"] = torch.cuda.get_device_capability()
print(json.dumps(out))
PY
log checks "\"result\": $(tail -1 $W/env/checks.json)"
if [ ! -f $M/.complete ]; then
  JOB_DIR=$J FNX_GCS_BUCKET=arc2026-fnx-cache FNX_GCS_SIGNED=$J/gcs_signed_urls.json $V/bin/python - <<PY
import json, sys, time
sys.path.insert(0, "$J")
import gcs_cache
from pathlib import Path
ev = lambda kind, **k: print(json.dumps({"event": kind, **k}), flush=True)
ok = gcs_cache.fetch("$MODEL_NAME", Path("$M"), event=ev, workers=24)
sys.exit(0 if ok else 1)
PY
  [ $? -eq 0 ] || { log fetch_failed; exit 14; }
  touch $M/.complete
fi
log model "\"gb\": $(du -sb $M | awk '{printf "%.1f", $1/1e9}')"
# FA2 ships sm_80 cubins only; sm120 runs it through PTX JIT, so give the JIT cache room
export CUDA_CACHE_MAXSIZE=4294967296 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$V/bin/python -m vllm.entrypoints.openai.api_server --model $M --served-model-name dots3 --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size 1 --max-model-len 98304 --max-num-seqs $LANES --gpu-memory-utilization 0.92 --max-num-batched-tokens 4096 \
  --kv-cache-dtype auto --block-size 64 --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
  > $W/server.log 2>&1 &
SP=$!
for i in $(seq 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
if ! curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
  log server_failed "\"tail\": $(tail -c 1500 $W/server.log | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')"; exit 1
fi
log server_ready "\"kv\": $(grep -E 'GPU KV cache size|Maximum concurrency' $W/server.log | sed 's/.*\] //' | head -2 | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))'), \"plugin_lines\": $(grep -ci 'dots3_sm120\|FLASHINFER_MLA_SPARSE_SM120' $W/server.log)"
# smoke: a short reasoning answer must be coherent before spending the panel
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"dots3","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":2048,"temperature":0}' \
  > $W/smoke.json; log smoke "\"reply\": $(python3 -c "import json;r=json.load(open('$W/smoke.json'));m=r['choices'][0]['message'];print(json.dumps({'content':(m.get('content') or '')[:200],'reasoning_chars':len(m.get('reasoning_content') or m.get('reasoning') or '')}))" 2>/dev/null || echo null)"
LEFT=$(( BUDGET - ($(date +%s) - T0) - 300 ))
timeout $LEFT $V/bin/python $J/direct_arm.py --challenges $J/eval_challenges.json --targets $J/panel_v60.json --out $W/direct \
  --base-url http://127.0.0.1:$PORT --model dots3 --effort xhigh --max-tokens 65536 --attempts 1 --concurrency $LANES --chain-tests \
  --context-tokens 98304 --seed-base 20261031 --template $J/arcprize_system_prompt.txt --resume --save-traces \
  --deadline-seconds $(( LEFT > 600 ? LEFT - 120 : 300 )) > $W/direct.log 2>&1
python3 - $W/direct $J/eval_solutions.json <<'PY' > $W/panel_score.json
import json, sys
from pathlib import Path
d, sol = Path(sys.argv[1]), json.load(open(sys.argv[2]))
recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if l.strip()] if (d / "records.jsonl").exists() else []
oc = {"solved": 0, "wrong": 0, "nogrid": 0, "capped": 0}
for r in recs:
    o = "capped" if r.get("finish") == "length" else ("nogrid" if r.get("grid") is None else ("solved" if r["grid"] == sol[r["task"]][r["test_index"]] else "wrong"))
    oc[o] += 1
toks = sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in recs)
print(json.dumps({"records": len(recs), **oc, "completion_tokens": toks}))
PY
log score "\"result\": $(cat $W/panel_score.json)"
grep -E "Avg generation throughput" $W/server.log | tail -3 > $W/throughput_tail.txt
kill $SP; log end
