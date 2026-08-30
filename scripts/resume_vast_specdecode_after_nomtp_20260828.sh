#!/usr/bin/env bash
set -euo pipefail

# Resume contract 49013012 after the frozen no-MTP benchmark is durable.
# This script owns only the server on loopback port 8000 and the bakeoff files.

repo=/workspace/arc2026
bake_root=/workspace/eval_out/qwen38_fp8_tp2_specdecode_multiturn_bakeoff_vast49013012_20260828
direct_root=/workspace/eval_out/qwen38_fp8_tp2_nocustomar_nothink_direct_airv4_consensus3_holdout15_vast49013012_20260828
log=$bake_root/resume_after_nomtp.log
deadline_epoch=$(date -u -d '2026-08-28 19:18:25Z' +%s)
min_dflash_seconds=4200

mkdir -p "$bake_root"
exec > >(tee -a "$log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

listener_pid() {
  python3 - <<'PY'
import glob
import os

listener_inodes = set()
for table in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        lines = open(table, encoding="ascii").read().splitlines()[1:]
    except OSError:
        continue
    for line in lines:
        fields = line.split()
        if len(fields) > 9 and fields[1].endswith(":1F40") and fields[3] == "0A":
            listener_inodes.add(fields[9])

for proc_dir in glob.glob("/proc/[0-9]*"):
    pid = proc_dir.rsplit("/", 1)[-1]
    try:
        for fd in os.scandir(proc_dir + "/fd"):
            try:
                target = os.readlink(fd.path)
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in listener_inodes:
                print(pid)
                raise SystemExit(0)
    except OSError:
        continue
PY
}

wait_health() {
  local expected_pid=$1
  for _ in $(seq 1 360); do
    if ! kill -0 "$expected_pid" 2>/dev/null; then
      return 1
    fi
    if [[ "$(listener_pid)" != "$expected_pid" ]]; then
      sleep 5
      continue
    fi
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == qwen38-27b-fp8 ]] && return 0
    fi
    sleep 5
  done
  return 1
}

stop_server() {
  local pid=$1
  [[ -r /proc/$pid/stat ]] || return 0
  say "gracefully stopping server pid=$pid"
  kill -TERM "$pid"
  for _ in $(seq 1 180); do
    [[ -r /proc/$pid/stat ]] || return 0
    sleep 1
  done
  say "server pid=$pid did not stop cleanly" >&2
  return 1
}

launch_server() {
  local label=$1 launcher=$2 server_log=$3
  say "launching $label"
  setsid bash "$launcher" >"$server_log" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" >"$bake_root/${label}.pid"
  wait_health "$pid"
  say "$label healthy at pid=$pid"
}

run_benchmark() {
  local label=$1 output=$2
  say "warming $label"
  python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "${label}_warmup" \
    --concurrency 1 \
    --rounds 1 \
    --repetitions 1 \
    --max-tokens 128 \
    --thinking-budget 64 \
    --temperature 0 \
    --timeout 600 \
    --output "$bake_root/${label}.warmup.json" >/dev/null
  say "benchmarking $label"
  python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$label" \
    --concurrency 8 \
    --rounds 3 \
    --repetitions 2 \
    --max-tokens 1024 \
    --thinking-budget 512 \
    --temperature 0 \
    --timeout 900 \
    --output "$output"
}

restore_mtp() {
  set +e
  local live_pid
  live_pid=$(listener_pid)
  if [[ -n "$live_pid" ]]; then
    stop_server "$live_pid" || true
  fi
  launch_server mtp1 \
    "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
    "$bake_root/mtp1.restore.server.log" || true
}

on_error() {
  local rc=$?
  trap - ERR
  say "resume failed rc=$rc; restoring MTP-1"
  restore_mtp
  exit "$rc"
}
trap on_error ERR

(
  cd "$direct_root"
  sha256sum -c SHA256SUMS >/dev/null
)
python3 - "$direct_root/independent_airv_audit.json" "$bake_root/nomtp_nocustomar.json" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1]))
nomtp = json.load(open(sys.argv[2]))
if audit.get("ok") is not True:
    raise SystemExit("direct AIRV audit failed")
if (audit.get("coverage") or {}) != {
    "queries": 25, "rollouts": 100, "tasks": 15, "views_per_query": 4
}:
    raise SystemExit("direct AIRV coverage mismatch")
if len(nomtp.get("repetitions") or []) != 2:
    raise SystemExit("no-MTP benchmark is incomplete")
print("verified direct audit and durable no-MTP benchmark")
PY

mtp_pid=$(cat "$bake_root/mtp1.pid")
say "waiting for exact restored MTP-1 pid=$mtp_pid"
wait_health "$mtp_pid"
run_benchmark mtp1 "$bake_root/mtp1.json"
python3 "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" \
  --mtp "$bake_root/nomtp_nocustomar.json" \
  --dflash "$bake_root/mtp1.json" \
  --minimum-speedup 1.10 \
  --output "$bake_root/nomtp_vs_mtp1.json" || true

remaining=$((deadline_epoch - $(date -u +%s)))
if (( remaining < min_dflash_seconds )); then
  say "only ${remaining}s remain before the destroy guard; preserving MTP-1 and skipping DFlash2"
  sums_tmp=$(mktemp /tmp/arc-vast-specdecode-sums.XXXXXX)
  find "$bake_root" -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" "$bake_root/SHA256SUMS"
  trap - ERR
  exit 0
fi

stop_server "$mtp_pid"
say "installing exact pinned DFlash2-capable vLLM"
bash "$repo/scripts/install_vast_vllm_dflash2_pinned.sh" \
  >"$bake_root/dflash2.install.log" 2>&1
launch_server dflash2 \
  "$repo/scripts/launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh" \
  "$bake_root/dflash2.server.log"
dflash_pid=$(cat "$bake_root/dflash2.pid")
run_benchmark dflash2 "$bake_root/dflash2.json"

comparison_rc=0
python3 "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" \
  --mtp "$bake_root/mtp1.json" \
  --dflash "$bake_root/dflash2.json" \
  --minimum-speedup 1.10 \
  --output "$bake_root/mtp1_vs_dflash2.json" || comparison_rc=$?
if [[ "$comparison_rc" != 0 ]]; then
  say "DFlash2 failed the exact-output 10% speed gate; restoring MTP-1"
  stop_server "$dflash_pid"
  launch_server mtp1 \
    "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
    "$bake_root/mtp1.final.server.log"
else
  say "DFlash2 passed the exact-output 10% speed gate and remains loaded"
fi

sums_tmp=$(mktemp /tmp/arc-vast-specdecode-sums.XXXXXX)
find "$bake_root" -type f ! -name SHA256SUMS -print0 | sort -z | \
  xargs -0 sha256sum >"$sums_tmp"
mv "$sums_tmp" "$bake_root/SHA256SUMS"
(
  cd "$bake_root"
  sha256sum -c SHA256SUMS >/dev/null
)
say "resume bakeoff terminal and checksummed"
trap - ERR
