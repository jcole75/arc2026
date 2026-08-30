#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_mixedkv_l4_memory_preflight_gh200a_20260830
plan=$repo/docs/experiments/qwen38_q4_mixedkv_l4_memory_preflight_gh200a_plan_20260830.json
runtime_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/build-allquants-sm90/bin
runtime=$runtime_dir/llama-server
source_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants
model=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
container=qwen38-opencode-precommit-fixed-c30
unit=arc-gh200a-qwen38-q4-mixedkv-l4-preflight-20260830.service
port=8011

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
    sudo systemctl stop '$unit' 2>/dev/null || true
    sudo docker start '$container' >/dev/null 2>&1 || true
  " || true
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      return 0
    fi
    sleep 10
  done
  return 1
}

cd "$repo"
if [[ -e "$archive/MIXEDKV_PREFLIGHT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing mixed-KV preflight: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" ]]
say 'waiting for the q4-KV c8 quality archive'
while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

work=$(mktemp -d /tmp/qwen38-mixedkv-preflight.XXXXXX)
archive_stage=
cleanup() {
  restore_vllm || true
  if [[ -n "${work:-}" && -d "$work" ]]; then rm -rf -- "$work"; fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then rm -rf -- "$archive_stage"; fi
}
trap cleanup EXIT

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test \"\$(sha256sum '$model' | cut -d ' ' -f1)\" = bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
  test \"\$(sha256sum '$runtime' | cut -d ' ' -f1)\" = c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81
  test \"\$(sha256sum '$runtime_dir/libggml-cuda.so.0.20.2' | cut -d ' ' -f1)\" = 02ae10a95cfad81ab1abf1c83ff9599f06edd9bd446f49689a8a60b75ceeb67a
  test \"\$(git -C '$source_dir' rev-parse HEAD)\" = fe8156f789011f6ea0baf6917ea09f88b89d9554
  grep -qx 'GGML_CUDA_FA_ALL_QUANTS:BOOL=ON' '$source_dir/build-allquants-sm90/CMakeCache.txt'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker stop -t 90 '$container'
  for _ in \$(seq 1 90); do if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi; sleep 1; done
  ! pgrep -af '[V]LLM::EngineCore' | grep -q .
"

printf '%s\n' '[]' >"$work/results.json"
selected=0
for ctx in 65536 61440 57344; do
  total=$((ctx * 2))
  alias="qwen38-q4-mixedkv-${ctx}-c2-preflight"
  say "starting mixed-KV preflight at ${ctx} tokens per slot"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
    sudo systemctl stop '$unit' 2>/dev/null || true
    sudo systemd-run --unit='$unit' --collect --property=TimeoutStopSec=90 \
      --working-directory='$runtime_dir' --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=LD_LIBRARY_PATH='$runtime_dir' \
      '$runtime' --model '$model' --host 127.0.0.1 --port '$port' --alias '$alias' \
      --ctx-size '$total' --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 --cache-type-v q4_0 \
      --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 2 --cont-batching \
      --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
      --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --reasoning on \
      --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 \
      --no-reasoning-preserve --metrics
  "
  ready=false
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "curl -fsS --max-time 5 http://127.0.0.1:$port/health >/dev/null"; then ready=true; break; fi
    if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$unit'"; then break; fi
    sleep 5
  done
  [[ "$ready" == true ]]
  result=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "python3 - '$ctx' '$alias' '$port' <<'PY'
import json, subprocess, sys, threading, time, urllib.request
ctx=int(sys.argv[1]); alias=sys.argv[2]; port=int(sys.argv[3])
props=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/props',timeout=5))
slots=int(props.get('total_slots') or props.get('n_parallel') or 0)
nctx=int(props.get('n_ctx') or props.get('default_generation_settings',{}).get('n_ctx') or 0)
hbm=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
payload=json.dumps({'model':alias,'messages':[{'role':'user','content':'Write a compact Python function that returns the first 256 Fibonacci numbers, then briefly explain its time complexity.'}],'max_tokens':256,'temperature':0.0}).encode()
holder={}
def request():
    t0=time.monotonic()
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=payload,headers={'Content-Type':'application/json'})
    try:
        holder['response']=json.load(urllib.request.urlopen(req,timeout=300))
    except Exception as exc:
        holder['error']=repr(exc)
    holder['seconds']=time.monotonic()-t0
t=threading.Thread(target=request); t.start(); utils=[]
while t.is_alive():
    try:
        utils.append(int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]))
    except Exception:
        pass
    time.sleep(.2)
t.join()
usage=(holder.get('response') or {}).get('usage') or {}
tokens=int(usage.get('completion_tokens') or 0); seconds=float(holder.get('seconds') or 0)
out={'context_per_slot':ctx,'total_slots':slots,'reported_context_per_slot':nctx,'hbm_used_mib':hbm,'hbm_limit_mib':23000,'completion_tokens':tokens,'request_seconds':seconds,'completion_tokens_per_second':tokens/seconds if seconds else 0.0,'peak_gpu_utilization_percent':max(utils) if utils else 0,'request_error':holder.get('error')}
out['passed']=slots==2 and nctx==ctx and hbm<=23000 and tokens>=16 and out['completion_tokens_per_second']>=2.0 and out['peak_gpu_utilization_percent']>=50 and not out['request_error']
print(json.dumps(out,sort_keys=True))
PY")
  printf '%s\n' "$result" >"$work/result-${ctx}.json"
  python3 - "$work/results.json" "$work/result-${ctx}.json" <<'PY'
import json,sys
p=sys.argv[1]; rows=json.load(open(p)); rows.append(json.load(open(sys.argv[2]))); json.dump(rows,open(p,'w'),indent=2,sort_keys=True)
PY
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$unit' --no-pager" \
    >"$work/server-${ctx}.journal.log" 2>/dev/null || true
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl stop '$unit'"
  if python3 - "$work/result-${ctx}.json" <<'PY'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('passed') else 1)
PY
  then selected=$ctx; break; fi
done

python3 - "$work/results.json" "$work/summary.json" "$selected" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1])); selected=int(sys.argv[3])
json.dump({'protocol':'qwen38-q4-mixedkv-l4-memory-preflight-gh200a-v1','selected_context_per_slot':selected or None,'quality_evidence':False,'results':rows},open(sys.argv[2],'w'),indent=2,sort_keys=True)
PY
cp --reflink=auto "$plan" "$0" "$work/"
restore_vllm
touch "$work/MIXEDKV_PREFLIGHT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
archive_stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$archive_stage/"
(cd "$archive_stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive_stage"
mv "$archive_stage" "$archive"
archive_stage=
trap - EXIT
rm -rf -- "$work"
say "mixed-KV L4 preflight complete: selected_context_per_slot=${selected:-0}"
