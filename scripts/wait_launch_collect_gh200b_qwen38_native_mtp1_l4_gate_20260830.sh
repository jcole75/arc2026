#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-native-mtp1-l4-gate-20260830
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_native_mtp1_l4_gate_gh200b_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_l4_gate_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_native_mtp1_l4_gate_gh200b_20260830
unit=arc-gh200b-qwen38-native-mtp1-l4-gate-20260830.service
tmp=$(mktemp -d /tmp/qwen38-native-mtp1-l4-gate-bundle.XXXXXX)
stage=
cleanup() { [[ ! -d "$tmp" ]] || rm -rf -- "$tmp"; [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"; }
say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
trap cleanup EXIT
mkdir -p "$tmp/scripts" "$tmp/docs/experiments"
cp "$repo/scripts/run_gh200b_qwen38_native_mtp1_l4_gate_20260830.sh" \
  "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
  "$repo/scripts/compare_matched_spec_decode_benchmarks.py" "$tmp/scripts/"
cp "$repo/docs/experiments/qwen38_native_mtp1_l4_gate_gh200b_plan_20260830.json" "$tmp/docs/experiments/"
manifest=$(mktemp /tmp/qwen38-native-mtp1-bundle-manifest.XXXXXX)
(cd "$tmp" && find . -type f -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$tmp/SHA256SUMS"
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -d '$remote_bundle'"; then
  # A fail-closed retry may reuse only the exact, already staged bundle.
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_root'; cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
else
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
  rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
fi
say 'native MTP1 gate staged; waiting for DFlash2 archive'
while [[ ! -e "$predecessor/RESULT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  test \"\$(sudo docker inspect qwen38-nvfp4-opencode-taskgroup-c30 --format '{{.State.Running}}')\" = true
  curl -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS
  sudo systemd-run --unit='$unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=120 \
    /bin/bash '$remote_bundle/scripts/run_gh200b_qwen38_native_mtp1_l4_gate_20260830.sh'
"
say "launched $unit"
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/RESULT_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    mkdir -p "${archive}.failed"
    rsync -a --checksum "$host:$remote_root/" "${archive}.failed/"
    exit 13
  fi
  sleep 20
done
[[ ! -e "$archive" ]]
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$host:$remote_root/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
say "immutable native MTP1 L4 gate archive complete: $archive"
