#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
bundle_name=qwen38-native-dflash2-corrected-l4-gate-retry2-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_corrected_l4_gate_retry2_gh200a_20260830
predecessor=/media/jcole75/8T/arc2026-runs/w512_conjoint_verifier_seed44_step1000_full30_eval_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_corrected_l4_gate_retry2_gh200a_20260830
unit=arc-gh200a-qwen38-native-dflash2-corrected-l4-gate-retry2-20260830.service
previous_unit=arc-gh200a-qwen38-native-dflash2-corrected-l4-gate-20260830.service
staging_unit=arc-gh200a-stage-qwen38-dflash2-runtime-20260830.service
container=qwen38-opencode-precommit-fixed-c30
server=/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90/bin/llama-server
draft=/home/ubuntu/models/qwen38-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
server_sha=d3a1cffb6ad764ed3a3e513de43eff7af064de7ae4a393b2fa2d657a48fdce76
draft_sha=1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd
tmp=$(mktemp -d /tmp/qwen38-native-dflash2-corrected-l4-gate-retry2-bundle.XXXXXX)
collection=

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cleanup() {
  [[ ! -d "$tmp" ]] || rm -rf -- "$tmp"
  [[ -z "${collection:-}" || ! -d "$collection" ]] || rm -rf -- "$collection"
}
trap cleanup EXIT

mkdir -p "$tmp/scripts" "$tmp/docs/experiments"
cp "$repo/scripts/run_gh200a_qwen38_native_dflash2_corrected_l4_gate_20260830.sh" \
  "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
  "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" "$tmp/scripts/"
cp "$repo/docs/experiments/qwen38_native_dflash2_corrected_l4_gate_gh200a_plan_20260830.json" \
  "$tmp/docs/experiments/"
(
  cd "$tmp"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  if test -e '$remote_bundle'; then
    cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS
  else
    mkdir -p '$remote_bundle'
  fi
"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
say 'corrected DFlash2 gate staged; waiting for seed-44 archive and runtime staging'

while [[ ! -e "$predecessor/SHA256SUMS" ]]; do sleep 15; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$staging_unit'"; do
  sleep 15
done
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$previous_unit'"; do
  sleep 15
done

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS
  test \"\$(git -C /home/ubuntu/llama.cpp-dflash2-0b5be7e4 rev-parse HEAD)\" = 0b5be7e4a25862bc2777d0c47eae18788a8c963a
  echo '$server_sha  $server' | sha256sum -c --quiet
  echo '$draft_sha  $draft' | sha256sum -c --quiet
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[e]valuate_candidate_input_verifier.py|[p]retrain.py' | grep -q .
  test \"\$(sudo docker inspect -f '{{.State.Running}}' '$container')\" = true
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  engine_pid=\$(pgrep -f '[V]LLM::EngineCore')
  test -n \"\$engine_pid\"
  while read -r gpu_pid; do
    test -z \"\$gpu_pid\" || test \"\$gpu_pid\" = \"\$engine_pid\"
  done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
  sudo systemd-run --unit='$unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=120 /bin/bash \
    '$remote_bundle/scripts/run_gh200a_qwen38_native_dflash2_corrected_l4_gate_20260830.sh'
"
say "launched corrected DFlash2 gate as $unit"

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_root/RESULT_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_root/FAILED'"; then
    failed_archive=${archive}.failed
    if [[ ! -e "$failed_archive" ]]; then
      mkdir -p "$failed_archive"
      rsync -a --checksum "$host:$remote_root/" "$failed_archive/"
    fi
    exit 13
  fi
  sleep 20
done

[[ ! -e "$archive" ]]
collection=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$host:$remote_root/" "$collection/"
(cd "$collection" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$collection"
mv "$collection" "$archive"
collection=
say "immutable corrected DFlash2 gate archive complete: $archive"
