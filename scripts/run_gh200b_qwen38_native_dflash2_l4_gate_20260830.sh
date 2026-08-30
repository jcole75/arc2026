#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=/home/ubuntu/arc2026-staged/qwen38-native-dflash2-l4-gate-20260830
readonly root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_l4_gate_gh200b_20260830
readonly runtime_root=/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90
readonly server=$runtime_root/bin/llama-server
readonly base=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft=/home/ubuntu/models/qwen38-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly container=qwen38-nvfp4-opencode-taskgroup-c30
readonly alias=qwen38-native-spec-gate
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
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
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
      model=$(curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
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

run_benchmark() {
  local arm=$1
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 1 --repetitions 1 --max-tokens 128 \
    --thinking-budget 64 --temperature 0 --seed 260830 --timeout 600 \
    --output "$root/$arm.warmup.json" >"$root/$arm.warmup.stdout.log"
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 3 --repetitions 2 --max-tokens 1024 \
    --thinking-budget 512 --temperature 0 --seed 260830 --timeout 900 \
    --output "$root/$arm.json" >"$root/$arm.stdout.log"
  process_memory_mib >"$root/$arm.terminal_memory_mib.txt"
  curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/$arm.terminal.metrics.txt"
}

[[ ! -e "$root" ]]
mkdir -p "$root"
cd "$bundle"
sha256sum -c --quiet SHA256SUMS
printf '%s  %s\n' bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$base" | sha256sum -c -
printf '%s  %s\n' d3a1cffb6ad764ed3a3e513de43eff7af064de7ae4a393b2fa2d657a48fdce76 "$server" | sha256sum -c -
printf '%s  %s\n' 1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd "$draft" | sha256sum -c -
[[ "$(git -C /home/ubuntu/llama.cpp-dflash2-0b5be7e4 rev-parse HEAD)" == 0b5be7e4a25862bc2777d0c47eae18788a8c963a ]]
! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
for unit in arc-gh200b-qwen38-q4-q8kv-65k-l4replica-{1,2,3,4}-20260830.service; do
  [[ "$(sudo systemctl is-active "$unit" 2>/dev/null || true)" != active ]]
done
[[ "$(sudo docker inspect "$container" --format '{{.State.Running}}')" == true ]]
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
sudo docker stop -t 90 "$container" >/dev/null
for _ in $(seq 1 90); do
  pgrep -af '[V]LLM::EngineCore' | grep -q . || break
  sleep 1
done
! pgrep -af '[V]LLM::EngineCore' | grep -q .

launch_arm mtp2 --spec-type draft-mtp --spec-draft-n-max 2
mtp_loaded=$(cat "$root/mtp2.loaded_memory_mib.txt")
[[ "$mtp_loaded" =~ ^[0-9]+$ && "$mtp_loaded" -le 23000 ]]
run_benchmark mtp2
stop_server
sleep 5

launch_arm dflash2 --spec-type draft-dflash --spec-draft-model "$draft" \
  --spec-draft-n-max 7 --spec-draft-ngl 999 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
dflash_loaded=$(cat "$root/dflash2.loaded_memory_mib.txt")
if [[ ! "$dflash_loaded" =~ ^[0-9]+$ || "$dflash_loaded" -gt 23000 ]]; then
  printf 'dflash_loaded_memory_mib=%s maximum=23000\n' "$dflash_loaded" >"$root/REJECTED_MEMORY"
  python3 - "$root" "$mtp_loaded" "$dflash_loaded" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1])
(r/'result.json').write_text(json.dumps({
  'promoted': False, 'reason': 'dflash_memory_exceeds_l4_gate',
  'maximum_process_memory_mib': 23000,
  'mtp2_loaded_memory_mib': int(sys.argv[2]),
  'dflash2_loaded_memory_mib': int(sys.argv[3]),
}, indent=2, sort_keys=True)+'\n')
PY
  stop_server
else
  run_benchmark dflash2
  stop_server
  set +e
  python3 "$bundle/scripts/compare_vllm_spec_decode_benchmarks.py" \
    --mtp "$root/mtp2.json" --dflash "$root/dflash2.json" \
    --minimum-speedup 1.10 --output "$root/comparison.json" >"$root/comparison.stdout.log"
  compare_rc=$?
  set -e
  python3 - "$root" "$mtp_loaded" "$dflash_loaded" "$compare_rc" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]); report=json.loads((r/'comparison.json').read_text())
report.update({
  'maximum_process_memory_mib': 23000,
  'mtp2_loaded_memory_mib': int(sys.argv[2]),
  'dflash2_loaded_memory_mib': int(sys.argv[3]),
  'comparison_exit_code': int(sys.argv[4]),
})
(r/'result.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
(r/('PROMOTED' if report['promoted'] else 'REJECTED')).write_text(''+__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()+'\n')
PY
fi

cp "$bundle/docs/experiments/qwen38_native_dflash2_l4_gate_gh200b_plan_20260830.json" "$root/"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
touch "$root/RESULT_COMPLETE"
manifest=$(mktemp /tmp/qwen38-native-dflash2-result-manifest.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "native DFlash2 L4 gate complete: $(cat "$root/result.json")"
