#!/usr/bin/env bash
set -Eeuo pipefail

instance_id=${VAST_INSTANCE_ID:?VAST_INSTANCE_ID is required}
expected_label=${VAST_EXPECTED_LABEL:-arc-native-dflash2-actual-l4-20260830}
remote_host=${VAST_REMOTE_HOST:?VAST_REMOTE_HOST is required}
remote_port=${VAST_REMOTE_PORT:?VAST_REMOTE_PORT is required}
remote_key=${VAST_REMOTE_KEY:-/home/jcole75/.ssh/vast_ai_ed25519}
repo=/home/jcole75/arc2026
remote_bundle=/workspace/qwen38-native-dflash2-actual-l4-gate-20260830
remote_root=/workspace/qwen38-native-dflash2-actual-l4-gate-result-20260830
archive=${VAST_ARCHIVE:-/media/jcole75/8T/arc2026-runs/vast-native-dflash2-actual-l4-${instance_id}-20260830}
bootstrap_log=${VAST_BOOTSTRAP_LOG:-${archive}.bootstrap.log}

mkdir -p "$archive"
exec > >(tee -a "$bootstrap_log") 2>&1

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i "$remote_key" -p "$remote_port" "$remote_host")
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"

destroy_instance() {
  set +e
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" --expected-label "$expected_label" --env-file "$repo/.env"
  set -e
}

sync_archive() {
  set +e
  rsync -a --partial -e "$rsync_shell" "$remote_host:$remote_root/" "$archive/"
  set -e
}

on_error() {
  local rc=$?
  trap - ERR
  say "actual-L4 gate failed rc=$rc; preserving available evidence and destroying bounded rental"
  sync_archive
  destroy_instance
  exit "$rc"
}
trap on_error ERR

/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" --expected-label "$expected_label" \
  --env-file "$repo/.env" --dry-run

say "waiting for SSH on exact label-checked one-L4 rental"
for _ in $(seq 1 180); do
  if ssh "${ssh_args[@]}" true >/dev/null 2>&1; then break; fi
  sleep 10
done
ssh "${ssh_args[@]}" true
ssh "${ssh_args[@]}" 'nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader; df -h /workspace'

stage=$(mktemp -d /tmp/vast-native-dflash2-l4-stage.XXXXXX)
mkdir -p "$stage/scripts" "$stage/docs/experiments"
cp "$repo/scripts/run_vast_native_dflash2_actual_l4_gate_20260830.sh" \
  "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
  "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" "$stage/scripts/"
cp "$repo/docs/experiments/qwen38_native_dflash2_actual_l4_gate_plan_20260830.json" \
  "$stage/docs/experiments/"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
ssh "${ssh_args[@]}" "test ! -e '$remote_bundle'; mkdir '$remote_bundle'"
rsync -a --checksum -e "$rsync_shell" "$stage/" "$remote_host:$remote_bundle/"
ssh "${ssh_args[@]}" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say "starting actual-L4 MTP2 versus DFlash2 K4/K7 gate"
ssh "${ssh_args[@]}" "nohup setsid env VAST_GATE_BUNDLE='$remote_bundle' VAST_GATE_ROOT='$remote_root' /bin/bash '$remote_bundle/scripts/run_vast_native_dflash2_actual_l4_gate_20260830.sh' >'$remote_bundle/nohup.log' 2>&1 </dev/null & echo \$! >'$remote_bundle/run.pid'"
sleep 2
ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid')"

while true; do
  sync_archive
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then break; fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid') 2>/dev/null"; then
    say "remote gate exited without terminal marker"
    exit 30
  fi
  sleep 30
done

sync_archive
remote_rc=$(cat "$archive/TERMINAL.rc")
if [[ "$remote_rc" == 0 ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  chmod -R a-w "$archive"
fi
say "actual-L4 gate archived with rc=$remote_rc; destroying rental early"
destroy_instance
trap - ERR
exit "$remote_rc"
