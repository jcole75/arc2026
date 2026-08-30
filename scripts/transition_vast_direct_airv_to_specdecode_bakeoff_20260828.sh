#!/usr/bin/env bash
set -euo pipefail

# Contract 49013012 follow-up.  Wait for the exact direct-AIRV evaluator,
# preserve its audited terminal result, then compare serving backends with one
# frozen multi-turn transcript.  The external budget destroy timer remains the
# hard lifetime authority; this script never rents or extends an instance.

repo=/workspace/arc2026
direct_pid=20400
direct_starttime=935005741
direct_match=qwen38_fp8_tp2_nocustomar_nothink_direct_airv4_consensus3_holdout15_vast49013012_20260828
direct_root=/workspace/eval_out/$direct_match
direct_result=$direct_root/result.json
direct_audit=$direct_root/independent_airv_audit.json
direct_sums=$direct_root/SHA256SUMS
initial_server_pid=10544
initial_server_starttime=934749044
bake_root=/workspace/eval_out/qwen38_fp8_tp2_specdecode_multiturn_bakeoff_vast49013012_20260828
log=$bake_root/transition.log
deadline_epoch=$(date -u -d '2026-08-28 19:18:25Z' +%s)
min_dflash_seconds=4200

mkdir -p "$bake_root"
exec > >(tee -a "$log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

pid_identity() {
  local pid=$1 expected_starttime=$2
  [[ -r /proc/$pid/stat ]] || return 1
  [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$expected_starttime" ]]
}

direct_is_live() {
  pid_identity "$direct_pid" "$direct_starttime" || return 1
  tr '\0' ' ' <"/proc/$direct_pid/cmdline" | grep -F -- "$direct_match" >/dev/null
}

wait_health() {
  local expected_pid=$1
  for _ in $(seq 1 360); do
    if ! kill -0 "$expected_pid" 2>/dev/null; then
      return 1
    fi
    local listener_pid
    listener_pid=$(fuser -n tcp 8000 2>/dev/null | awk '{print $1}' || true)
    if [[ "$listener_pid" != "$expected_pid" ]]; then
      sleep 5
      continue
    fi
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      if [[ "$model" == qwen38-27b-fp8 ]]; then
        return 0
      fi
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
  say "server pid=$pid did not stop cleanly; refusing a duplicate server" >&2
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
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    local live_pid
    live_pid=$(fuser -n tcp 8000 2>/dev/null | awk '{print $1}')
    if [[ -n "$live_pid" ]]; then
      stop_server "$live_pid" || true
    fi
  fi
  launch_server mtp1 "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
    "$bake_root/mtp1.restore.server.log" || true
}

on_error() {
  local rc=$?
  trap - ERR
  say "specdecode transition failed rc=$rc; attempting to leave MTP-1 healthy"
  restore_mtp
  exit "$rc"
}
trap on_error ERR

say "waiting for exact direct-AIRV evaluator pid=$direct_pid starttime=$direct_starttime"
while direct_is_live; do
  sleep 15
done
if [[ -e /proc/$direct_pid ]]; then
  say "direct evaluator PID identity changed; refusing transition" >&2
  exit 1
fi

[[ -s "$direct_result" && -s "$direct_audit" && -s "$direct_sums" ]]
(
  cd "$direct_root"
  sha256sum -c SHA256SUMS >/dev/null
)
python3 - "$direct_audit" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1]))
coverage = audit.get("coverage") or {}
runtime = audit.get("runtime") or {}
if audit.get("ok") is not True:
    raise SystemExit("direct AIRV audit did not pass")
if coverage != {"queries": 25, "rollouts": 100, "tasks": 15, "views_per_query": 4}:
    raise SystemExit(f"direct AIRV coverage mismatch: {coverage}")
if int(runtime.get("view_errors") or 0) != 0:
    raise SystemExit(f"direct AIRV has view errors: {runtime.get('view_errors')}")
print(json.dumps({"coverage": coverage, "scores": audit.get("scores"), "runtime": runtime}, sort_keys=True))
PY

nomtp_pid=$initial_server_pid
if ! pid_identity "$initial_server_pid" "$initial_server_starttime"; then
  say "original no-MTP server is no longer live; replacing the restored server with the frozen no-MTP control"
  live_pid=$(fuser -n tcp 8000 2>/dev/null | awk '{print $1}')
  [[ -n "$live_pid" ]]
  stop_server "$live_pid"
  launch_server nomtp_nocustomar \
    "$repo/scripts/launch_vast_qwen38_fp8_tp2_nocustomar_nomtp_arc_16k_c8.sh" \
    "$bake_root/nomtp_nocustomar.recovery.server.log"
  nomtp_pid=$(cat "$bake_root/nomtp_nocustomar.pid")
fi
run_benchmark nomtp_nocustomar "$bake_root/nomtp_nocustomar.json"
stop_server "$nomtp_pid"

launch_server mtp1 "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
  "$bake_root/mtp1.server.log"
mtp_pid=$(cat "$bake_root/mtp1.pid")
run_benchmark mtp1 "$bake_root/mtp1.json"
python3 "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" \
  --mtp "$bake_root/nomtp_nocustomar.json" \
  --dflash "$bake_root/mtp1.json" \
  --minimum-speedup 1.10 \
  --output "$bake_root/nomtp_vs_mtp1.json" || true

remaining=$((deadline_epoch - $(date -u +%s)))
if (( remaining < min_dflash_seconds )); then
  say "only ${remaining}s remain before the hard destroy guard; skipping DFlash2"
  find "$bake_root" -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >"$bake_root/SHA256SUMS"
  trap - ERR
  exit 0
fi

stop_server "$mtp_pid"
say "installing exact pinned DFlash2-capable vLLM"
bash "$repo/scripts/install_vast_vllm_dflash2_pinned.sh" \
  >"$bake_root/dflash2.install.log" 2>&1
launch_server dflash2 "$repo/scripts/launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh" \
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
  launch_server mtp1 "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
    "$bake_root/mtp1.final.server.log"
else
  say "DFlash2 passed the exact-output 10% speed gate and remains loaded"
fi

find "$bake_root" -type f ! -name SHA256SUMS -print0 | sort -z | \
  xargs -0 sha256sum >"$bake_root/SHA256SUMS"
sha256sum -c "$bake_root/SHA256SUMS" >/dev/null
say "specdecode bakeoff terminal and checksummed"
trap - ERR
