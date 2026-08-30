#!/usr/bin/env bash
set -Eeuo pipefail

instance_id=${VAST_INSTANCE_ID:?VAST_INSTANCE_ID is required}
expected_label=${VAST_EXPECTED_LABEL:?VAST_EXPECTED_LABEL is required}
remote_host=${VAST_REMOTE_HOST:?VAST_REMOTE_HOST is required}
remote_port=${VAST_REMOTE_PORT:?VAST_REMOTE_PORT is required}
remote_key=${VAST_REMOTE_KEY:-/home/jcole75/.ssh/vast_ai_ed25519}
repo=/home/jcole75/arc2026
remote_repo=/workspace/arc2026
remote_root=${VAST_REMOTE_ROOT:-/workspace/eval_out/qwen38_fp8_tp2_nomtp_vs_mtp1_matched_20260829}
archive=${VAST_ARCHIVE:-/media/jcole75/8T/arc2026-runs/vast-mtp1-matched-retry-20260829}
bootstrap_log=${VAST_BOOTSTRAP_LOG:-$archive/bootstrap.log}

mkdir -p "$archive"
exec > >(tee -a "$bootstrap_log") 2>&1

timestamp() { date -Is; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }

ssh_args=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=12
  -i "$remote_key"
  -p "$remote_port"
  "$remote_host"
)
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"

destroy_instance() {
  set +e
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" \
    --expected-label "$expected_label" \
    --env-file "$repo/.env"
  set -e
}

sync_archive() {
  set +e
  rsync -a --partial -e "$rsync_shell" \
    "$remote_host:$remote_root/" "$archive/"
  set -e
}

on_error() {
  local rc=$?
  trap - ERR TERM INT
  say "matched MTP bootstrap failed rc=$rc; archiving and destroying exact rental"
  sync_archive
  destroy_instance
  exit "$rc"
}
trap on_error ERR TERM INT

/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" \
  --expected-label "$expected_label" \
  --env-file "$repo/.env" \
  --dry-run

say "waiting for SSH on the exact label-checked rental"
for _ in $(seq 1 180); do
  if ssh "${ssh_args[@]}" true >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
ssh "${ssh_args[@]}" true
ssh "${ssh_args[@]}" \
  'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; df -h /workspace'

ssh "${ssh_args[@]}" "mkdir -p '$remote_repo/scripts' '$remote_root'"
for file in \
  install_vast_vllm_dflash2_pinned.sh \
  launch_vast_qwen38_fp8_tp2_nocustomar_nomtp_arc_16k_c8.sh \
  launch_vast_qwen38_fp8_tp2_nocustomar_mtp1_arc_16k_c8.sh \
  benchmark_vllm_multiturn_spec_decode.py \
  compare_vllm_spec_decode_benchmarks.py \
  compare_vllm_mtp_benchmarks.py
do
  rsync -a -e "$rsync_shell" \
    "$repo/scripts/$file" "$remote_host:$remote_repo/scripts/$file"
done

say "starting detached matched no-MTP then MTP K=1 benchmark"
ssh "${ssh_args[@]}" bash -s -- "$remote_repo" "$remote_root" <<'REMOTE'
set -Eeuo pipefail
repo=$1
root=$2
mkdir -p "$root"
cat >"$root/run.sh" <<'RUNNER'
#!/usr/bin/env bash
set -Eeuo pipefail
repo=/workspace/arc2026
root=${VAST_REMOTE_ROOT:?VAST_REMOTE_ROOT must be set}
exec > >(tee -a "$root/run.log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }
server_pid=""

stop_server() {
  [[ -n "$server_pid" && -r "/proc/$server_pid/stat" ]] || return 0
  kill -TERM "$server_pid" 2>/dev/null || true
  for _ in $(seq 1 180); do
    [[ -r "/proc/$server_pid/stat" ]] || { server_pid=""; return 0; }
    sleep 1
  done
  return 1
}

wait_health() {
  for _ in $(seq 1 480); do
    kill -0 "$server_pid" 2>/dev/null
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  return 1
}

launch_server() {
  local label=$1 launcher=$2
  GPU_MEMORY_UTILIZATION=0.90 setsid bash "$launcher" \
    >"$root/$label.server.log" 2>&1 < /dev/null &
  server_pid=$!
  printf '%s\n' "$server_pid" >"$root/$label.pid"
  wait_health
  say "$label healthy pid=$server_pid"
}

benchmark() {
  local label=$1
  python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "${label}_warmup" --concurrency 1 --rounds 1 --repetitions 1 \
    --max-tokens 128 --thinking-budget 64 --temperature 0 --timeout 600 \
    --output "$root/$label.warmup.json" >/dev/null
  python3 "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$label" --concurrency 8 --rounds 3 --repetitions 2 \
    --max-tokens 1024 --thinking-budget 512 --temperature 0 --timeout 900 \
    --output "$root/$label.json"
}

finish() {
  local rc=$?
  trap - EXIT
  stop_server || true
  printf '%s\n' "$rc" >"$root/TERMINAL.rc"
  (
    cd "$root"
    find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | \
      xargs -0 sha256sum >SHA256SUMS
  )
  exit "$rc"
}
trap finish EXIT

say "installing exact pinned vLLM build"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
bash "$repo/scripts/install_vast_vllm_dflash2_pinned.sh" \
  >"$root/install.log" 2>&1
export PATH="/workspace/vllm-dflash2-a9a17e709/bin:$PATH"

say "launching matched no-MTP control"
launch_server nomtp "$repo/scripts/launch_vast_qwen38_fp8_tp2_nocustomar_nomtp_arc_16k_c8.sh"
benchmark nomtp
stop_server

say "launching matched MTP K=1 challenger"
launch_server mtp1 "$repo/scripts/launch_vast_qwen38_fp8_tp2_nocustomar_mtp1_arc_16k_c8.sh"
benchmark mtp1
stop_server

comparison_rc=0
python3 "$repo/scripts/compare_vllm_mtp_benchmarks.py" \
  --nomtp "$root/nomtp.json" \
  --mtp "$root/mtp1.json" \
  --minimum-speedup 1.05 \
  --minimum-acceptance 0.80 \
  --output "$root/nomtp_vs_mtp1.json" || comparison_rc=$?
printf '%s\n' "$comparison_rc" >"$root/PROMOTION_GATE.rc"
say "matched MTP benchmark terminal comparison_rc=$comparison_rc"
RUNNER
chmod 0755 "$root/run.sh"
nohup setsid env VAST_REMOTE_ROOT="$root" bash "$root/run.sh" \
  >"$root/nohup.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$root/run.pid"
sleep 2
kill -0 "$(cat "$root/run.pid")"
REMOTE

while true; do
  sync_archive
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then
    break
  fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_root/run.pid') 2>/dev/null"; then
    say "remote process exited without terminal marker"
    exit 30
  fi
  sleep 30
done

sync_archive
(
  cd "$archive"
  sha256sum -c SHA256SUMS
)
remote_rc=$(cat "$archive/TERMINAL.rc")
if [[ "$remote_rc" == 0 ]]; then
  comparison_rc=0
  "$repo/.venv/bin/python" "$repo/scripts/compare_vllm_mtp_benchmarks.py" \
    --nomtp "$archive/nomtp.json" \
    --mtp "$archive/mtp1.json" \
    --minimum-speedup 1.05 \
    --minimum-acceptance 0.80 \
    --output "$archive/nomtp_vs_mtp1.local.json" || comparison_rc=$?
  printf '%s\n' "$comparison_rc" >"$archive/LOCAL_PROMOTION_GATE.rc"
fi
(
  cd "$archive"
  find . -maxdepth 1 -type f ! -name LOCAL_SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >LOCAL_SHA256SUMS
  sha256sum -c LOCAL_SHA256SUMS
)
say "matched MTP retry archived rc=$remote_rc; destroying rental early"
destroy_instance
trap - ERR TERM INT
exit "$remote_rc"
