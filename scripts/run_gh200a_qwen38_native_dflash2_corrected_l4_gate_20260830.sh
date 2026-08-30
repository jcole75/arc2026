#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=/home/ubuntu/arc2026-staged/qwen38-native-dflash2-corrected-l4-gate-retry2-20260830
readonly root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_corrected_l4_gate_retry2_gh200a_20260830
readonly plan=$bundle/docs/experiments/qwen38_native_dflash2_corrected_l4_gate_gh200a_plan_20260830.json
readonly runtime_root=/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90
readonly server=$runtime_root/bin/llama-server
readonly base=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft=/home/ubuntu/models/qwen38-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly container=qwen38-opencode-precommit-fixed-c30
readonly alias=qwen38-native-spec-corrected
readonly port=8001
server_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

stop_server() {
  if [[ -n "${server_pid:-}" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 90); do
      kill -0 "$server_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$server_pid" 2>/dev/null || true
  fi
  if [[ -n "${server_pid:-}" ]]; then wait "$server_pid" 2>/dev/null || true; fi
  server_pid=
}

restore_vllm() {
  stop_server
  sudo docker start "$container" >/dev/null 2>&1 || true
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == qwen38-nvfp4 ]] && return 0
    fi
    sleep 10
  done
  return 1
}

on_exit() {
  local rc=$?
  set +e
  restore_vllm
  if [[ "$completed" != true && -d "$root" ]]; then
    printf 'exit_code=%s timestamp=%s\n' "$rc" "$(date -Is)" >"$root/FAILED"
  fi
  exit "$rc"
}
trap on_exit EXIT

process_memory_mib() {
  nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits |
    awk -F, -v p="$server_pid" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==p) {print $2; found=1}} END {if (!found) exit 1}'
}

wait_server() {
  for _ in $(seq 1 180); do
    kill -0 "$server_pid" 2>/dev/null || return 1
    if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == "$alias" ]] && return 0
    fi
    sleep 5
  done
  return 1
}

launch_arm() {
  local arm=$1
  shift
  say "loading $arm server"
  LD_LIBRARY_PATH="$runtime_root/bin" CUDA_VISIBLE_DEVICES=0 \
    "$server" --model "$base" --host 127.0.0.1 --port "$port" --alias "$alias" \
      --ctx-size 65536 --n-gpu-layers 999 --flash-attn on \
      --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
      --threads 4 --parallel 1 --cont-batching --temp 1.0 --top-p 0.95 --top-k 20 \
      --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja \
      --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
      --reasoning-budget 8192 --no-reasoning-preserve --metrics "$@" \
      >"$root/$arm.server.log" 2>&1 &
  server_pid=$!
  printf '%s\n' "$server_pid" >"$root/$arm.server.pid"
  wait_server
  curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$root/$arm.props.json"
  process_memory_mib >"$root/$arm.loaded_memory_mib.txt"
}

validate_benchmark() {
  local arm=$1
  python3 - "$root/$arm.json" "$root/$arm.protocol.json" <<'PY'
import json,sys
from pathlib import Path
source,out=map(Path,sys.argv[1:])
doc=json.loads(source.read_text())
assert doc['contract']['concurrency']==1
assert doc['contract']['rounds']==3
assert doc['contract']['repetitions']==2
assert doc['contract']['max_tokens']==4096
assert doc['contract']['thinking_budget']==512
rows=[row for rep in doc['repetitions'] for session in rep['sessions'] for row in session['rounds']]
finish=[row.get('finish_reason') for row in rows]
length_limited=sum(reason in {'length','max_tokens'} for reason in finish)
null_finish=sum(reason is None for reason in finish)
tool_calls=sum(int(row.get('tool_calls') or 0) for row in rows)
payload={
    # A capped long-generation response is valid speed evidence when every
    # compared arm has the same semantic output, token count, and finish
    # profile.  The quality gate remains separate and must finish ARC tool use.
    'status':'pass' if len(rows)==6 and null_finish==0 and tool_calls>0 else 'fail',
    'request_count':len(rows),
    'finish_reasons':finish,
    'length_limited_requests':length_limited,
    'null_finish_reason_requests':null_finish,
    'tool_calls':tool_calls,
    'completion_tokens':sum(int(row.get('completion_tokens') or 0) for row in rows),
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
assert payload['status']=='pass', payload
PY
  curl -fsS --max-time 10 "http://127.0.0.1:$port/health" >/dev/null
  kill -0 "$server_pid"
}

run_benchmark() {
  local arm=$1
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 1 --repetitions 1 --max-tokens 256 \
    --thinking-budget 128 --temperature 0 --seed 260830 --timeout 600 \
    --output "$root/$arm.warmup.json" >"$root/$arm.warmup.stdout.log"
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 3 --repetitions 2 --max-tokens 4096 \
      --thinking-budget 512 --temperature 0 --seed 260831 --timeout 1200 \
    --output "$root/$arm.json" >"$root/$arm.stdout.log"
  validate_benchmark "$arm"
  process_memory_mib >"$root/$arm.terminal_memory_mib.txt"
  curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/$arm.terminal.metrics.txt"
}

expected_server_sha=$(python3 - "$plan" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['runtime']['server_sha256'])
PY
)
[[ "$expected_server_sha" =~ ^[0-9a-f]{64}$ ]]
[[ ! -e "$root" ]]
mkdir -p "$root"
cd "$bundle"
sha256sum -c --quiet SHA256SUMS
printf '%s  %s\n' bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$base" | sha256sum -c -
printf '%s  %s\n' "$expected_server_sha" "$server" | sha256sum -c -
printf '%s  %s\n' 1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd "$draft" | sha256sum -c -
[[ "$(git -C /home/ubuntu/llama.cpp-dflash2-0b5be7e4 rev-parse HEAD)" == 0b5be7e4a25862bc2777d0c47eae18788a8c963a ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[e]valuate_candidate_input_verifier.py' | grep -q .; then
  printf 'another evaluator is active\n' >&2
  exit 2
fi
if sudo docker inspect "$container" >/dev/null 2>&1; then
  sudo docker inspect "$container" | tee "$root/PRESERVED_VLLM_INSPECT.json" >/dev/null
  sudo docker stop -t 90 "$container" >/dev/null 2>&1 || true
fi
for _ in $(seq 1 90); do
  pgrep -af '[V]LLM::EngineCore' | grep -q . || break
  sleep 1
done
if pgrep -af '[V]LLM::EngineCore' | grep -q .; then
  printf 'vLLM engine did not drain\n' >&2
  exit 3
fi

declare -A spec_args
spec_args[mtp2]='--spec-type draft-mtp --spec-draft-n-max 2'
spec_args[dflash2_k4]='--spec-type draft-dflash --spec-draft-n-max 4'
spec_args[dflash2_k7]='--spec-type draft-dflash --spec-draft-n-max 7'

for arm in mtp2 dflash2_k4 dflash2_k7; do
  read -r -a args <<<"${spec_args[$arm]}"
  if [[ "$arm" == dflash2_* ]]; then
    args+=(--spec-draft-model "$draft" --spec-draft-ngl 999 \
      --spec-draft-type-k q8_0 --spec-draft-type-v q8_0)
  fi
  launch_arm "$arm" "${args[@]}"
  memory=$(cat "$root/$arm.loaded_memory_mib.txt")
  [[ "$memory" =~ ^[0-9]+$ && "$memory" -le 23000 ]]
  run_benchmark "$arm"
  stop_server
  sleep 5
done

for arm in dflash2_k4 dflash2_k7; do
  set +e
  python3 "$bundle/scripts/compare_vllm_spec_decode_benchmarks.py" \
    --mtp "$root/mtp2.json" --dflash "$root/$arm.json" \
    --minimum-speedup 1.05 --output "$root/$arm.comparison.json" \
    >"$root/$arm.comparison.stdout.log"
  printf '%s\n' "$?" >"$root/$arm.comparison.exit_code.txt"
  set -e
done

python3 - "$root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
rows=[]
for arm in ('dflash2_k4','dflash2_k7'):
    comparison=json.loads((root/f'{arm}.comparison.json').read_text())
    protocol=json.loads((root/f'{arm}.protocol.json').read_text())
    comparison['arm']=arm
    comparison['protocol']=protocol
    comparison['loaded_memory_mib']=int((root/f'{arm}.loaded_memory_mib.txt').read_text())
    rows.append(comparison)
passing=[row for row in rows if row['promoted'] and row['protocol']['status']=='pass']
if passing:
    selected=max(passing,key=lambda row:(min(row['wall_speedup'],row['throughput_speedup']),row['arm']))
    candidate=selected['arm']; promoted=True; reason='best_passing_dflash_arm'
else:
    candidate='mtp2'; promoted=False; reason='no_dflash_arm_cleared_protocol_and_1.05x_speed_gates'
payload={
    'promoted':promoted,'selected_candidate':candidate,'reason':reason,
    'maximum_process_memory_mib':23000,'minimum_speedup':1.05,
    'control_protocol':json.loads((root/'mtp2.protocol.json').read_text()),
    'control_loaded_memory_mib':int((root/'mtp2.loaded_memory_mib.txt').read_text()),
    'challengers':rows,
}
(root/'result.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
(root/('PROMOTED' if promoted else 'REJECTED')).write_text(candidate+'\n')
PY

cp "$plan" "$root/"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
touch "$root/RESULT_COMPLETE"
manifest=$(mktemp /tmp/qwen38-native-dflash2-corrected-result-manifest.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "corrected native DFlash2 L4 gate complete: $(cat "$root/result.json")"
