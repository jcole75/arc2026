#!/usr/bin/env bash
set -euo pipefail

instance_id=${VAST_INSTANCE_ID:-49093494}
expected_label=${VAST_EXPECTED_LABEL:-arc-qwen38-dflash2-20260829}
remote_host=${VAST_REMOTE_HOST:-root@ssh1.vast.ai}
remote_port=${VAST_REMOTE_PORT:-13494}
remote_key=/home/jcole75/.ssh/vast_ai_ed25519
repo=/home/jcole75/arc2026
remote_repo=/workspace/arc2026
remote_root=${VAST_REMOTE_ROOT:-/workspace/eval_out/qwen38_fp8_tp2_dflash2_bakeoff_vast49093494_20260829}
archive=${VAST_ARCHIVE:-/media/jcole75/8T/arc2026-runs/vast-dflash2-20260829/bakeoff}
bootstrap_log=${VAST_BOOTSTRAP_LOG:-/media/jcole75/8T/arc2026-runs/vast-dflash2-20260829/bootstrap.log}

mkdir -p "$archive"
exec > >(tee -a "$bootstrap_log") 2>&1

timestamp() { date -Is; }
say() { echo "[$(timestamp)] $*"; }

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
  trap - ERR
  say "bootstrap/monitor failed rc=$rc; archiving what exists and destroying the bounded rental"
  sync_archive
  destroy_instance
  exit "$rc"
}
trap on_error ERR

/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" \
  --expected-label "$expected_label" \
  --env-file "$repo/.env" \
  --dry-run

say "waiting for SSH on the exact label-checked rental"
for _ in $(seq 1 180); do
  if ssh "${ssh_args[@]}" 'true' >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
ssh "${ssh_args[@]}" 'true'

say "SSH ready; verifying GPUs and workspace"
ssh "${ssh_args[@]}" \
  'hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; df -h /workspace'

ssh "${ssh_args[@]}" "mkdir -p '$remote_repo/scripts' '$remote_root'"
for file in \
  install_vast_vllm_dflash2_pinned.sh \
  launch_vast_qwen38_fp8_tp2_nocustomar_nomtp_arc_16k_c8.sh \
  launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh \
  benchmark_vllm_multiturn_spec_decode.py \
  compare_vllm_spec_decode_benchmarks.py
do
  rsync -a -e "$rsync_shell" \
    "$repo/scripts/$file" "$remote_host:$remote_repo/scripts/$file"
done

say "starting detached matched no-MTP then DFlash2 bakeoff"
ssh "${ssh_args[@]}" bash -s -- "$remote_repo" "$remote_root" <<'REMOTE'
set -euo pipefail
repo=$1
root=$2
mkdir -p "$root"
cat >"$root/run.sh" <<'RUNNER'
#!/usr/bin/env bash
set -euo pipefail
repo=/workspace/arc2026
root=${VAST_REMOTE_ROOT:?VAST_REMOTE_ROOT must be set}
exec > >(tee -a "$root/run.log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

listener_pid() {
  fuser -n tcp 8000 2>/dev/null | awk '{print $1}' || true
}

wait_health() {
  local pid=$1
  for _ in $(seq 1 480); do
    kill -0 "$pid" 2>/dev/null || return 1
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  return 1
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

launch_server() {
  local label=$1 launcher=$2
  setsid bash "$launcher" >"$root/$label.server.log" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" >"$root/$label.pid"
  wait_health "$pid"
  say "$label healthy pid=$pid"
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
  local pid
  pid=$(listener_pid)
  [[ -z "$pid" ]] || stop_server "$pid" || true
  find "$root" -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >"$root/SHA256SUMS"
  echo "$rc" >"$root/TERMINAL.rc"
  exit "$rc"
}
trap finish EXIT

say "installing uv and exact pinned DFlash2-capable vLLM"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
bash "$repo/scripts/install_vast_vllm_dflash2_pinned.sh" \
  >"$root/install.log" 2>&1
export PATH="/workspace/vllm-dflash2-a9a17e709/bin:$PATH"

say "launching matched no-MTP control"
launch_server nomtp "$repo/scripts/launch_vast_qwen38_fp8_tp2_nocustomar_nomtp_arc_16k_c8.sh"
nomtp_pid=$(cat "$root/nomtp.pid")
benchmark nomtp
stop_server "$nomtp_pid"

say "launching pinned DFlash2 K=7"
launch_server dflash2 "$repo/scripts/launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh"
dflash_pid=$(cat "$root/dflash2.pid")
benchmark dflash2
stop_server "$dflash_pid"

comparison_rc=0
python3 "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" \
  --mtp "$root/nomtp.json" --dflash "$root/dflash2.json" \
  --minimum-speedup 1.10 --output "$root/nomtp_vs_dflash2.json" || comparison_rc=$?
echo "$comparison_rc" >"$root/PROMOTION_GATE.rc"
say "bakeoff terminal comparison_rc=$comparison_rc"
RUNNER
chmod 0755 "$root/run.sh"
nohup setsid env VAST_REMOTE_ROOT="$root" bash "$root/run.sh" >"$root/nohup.log" 2>&1 </dev/null &
echo "$!" >"$root/run.pid"
sleep 2
kill -0 "$(cat "$root/run.pid")"
REMOTE

say "remote bakeoff started; monitoring and copying fresh artifacts"
while true; do
  sync_archive
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then
    break
  fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_root/run.pid') 2>/dev/null"; then
    say "remote bakeoff process exited without terminal marker"
    sync_archive
    destroy_instance
    trap - ERR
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
say "remote bakeoff archived with terminal rc=$remote_rc; destroying rental early"
destroy_instance
trap - ERR
exit "$remote_rc"
