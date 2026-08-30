#!/usr/bin/env bash
set -Eeuo pipefail

repo=/workspace/arc2026
root=/workspace/eval_out/qwen38_fp8_tp2_dflash2_bakeoff_vast49095281_20260829
label=dflash2_retry98
launcher=$repo/scripts/launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh

timestamp() { date -u +%FT%TZ; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }

listener_pid() {
  fuser -n tcp 8000 2>/dev/null | awk '{print $1}' || true
}

stop_server() {
  local pid=$1
  [[ -r /proc/$pid/stat ]] || return 0
  kill -TERM "$pid"
  for _ in $(seq 1 180); do
    [[ -r /proc/$pid/stat ]] || return 0
    sleep 1
  done
  return 1
}

finish() {
  local rc=$?
  trap - EXIT
  local pid
  pid=$(listener_pid)
  [[ -z "$pid" ]] || stop_server "$pid" || true
  printf '%s\n' "$rc" >"$root/RETRY98_TERMINAL.rc"
  cp "$root/RETRY98_TERMINAL.rc" "$root/TERMINAL.rc"
  exit "$rc"
}
trap finish EXIT

cd "$repo"
[[ -s "$root/INITIAL_TERMINAL.rc" ]]
[[ "$(cat "$root/INITIAL_TERMINAL.rc")" == 1 ]]
[[ -s "$root/nomtp.json" ]]
[[ ! -e "$root/$label.json" ]]
[[ ! -e "$root/TERMINAL.rc" ]]

say "launching DFlash2 K=7 retry with measured gpu-memory-utilization=0.98" |
  tee -a "$root/run.log"
GPU_MEMORY_UTILIZATION=0.98 setsid bash "$launcher" +  >"$root/$label.server.log" 2>&1 < /dev/null &
server_pid=$!
printf '%s\n' "$server_pid" >"$root/$label.pid"

for _ in $(seq 1 480); do
  kill -0 "$server_pid" 2>/dev/null
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
say "$label healthy pid=$server_pid" | tee -a "$root/run.log"

python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" +  --label "${label}_warmup" --concurrency 1 --rounds 1 --repetitions 1 +  --max-tokens 128 --thinking-budget 64 --temperature 0 --timeout 600 +  --output "$root/$label.warmup.json" >/dev/null
python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" +  --label "$label" --concurrency 8 --rounds 3 --repetitions 2 +  --max-tokens 1024 --thinking-budget 512 --temperature 0 --timeout 900 +  --output "$root/$label.json"

stop_server "$server_pid"
python3 "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" +  --mtp "$root/nomtp.json" --dflash "$root/$label.json" +  --minimum-speedup 1.10 --output "$root/nomtp_vs_${label}.json" ||
  printf '%s\n' "$?" >"$root/RETRY98_PROMOTION_GATE.rc"
[[ -s "$root/RETRY98_PROMOTION_GATE.rc" ]] ||
  printf '0\n' >"$root/RETRY98_PROMOTION_GATE.rc"
say "DFlash2 retry terminal" | tee -a "$root/run.log"
