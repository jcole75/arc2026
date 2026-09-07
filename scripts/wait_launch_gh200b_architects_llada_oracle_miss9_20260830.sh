#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
bundle_name=architects-llada-oracle-miss9-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_oracle_miss9_gh200b_20260830
eval_unit=arc-gh200b-architects-llada-oracle-miss9-20260830.service
finalizer_unit=arc-local-finalize-gh200b-architects-llada-oracle-miss9-20260830.service
predecessor_unit=arc-gh200b-codet5-large-oracle-miss9-ttt-airv-20260830.service
predecessor_root=/home/ubuntu/arc2026/eval_out/codet5_large_oracle_miss9_ttt_airv_gh200b_20260830
launcher=$remote_bundle/scripts/launch_gh200b_architects_llada_oracle_miss9_20260830.sh
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
model_bytes=13960604928
config_sha=5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4
modeling_recursive_sha=8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e
archive=/media/jcole75/8T/arc2026-runs/architects_llada_oracle_miss9_gh200b_20260830
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
resources_mutated=false
rollback() {
  [[ "$resources_mutated" == true ]] || return 0
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}
tmp=$(mktemp -d /tmp/architects-llada-miss9-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src" "$tmp/docs/experiments"
cp "$repo/scripts/run_architects_llada_holdout.py" "$repo/scripts/score_architects_llada_holdout.py" \
  "$repo/scripts/launch_gh200b_architects_llada_oracle_miss9_20260830.sh" "$tmp/scripts/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$repo/src/" "$tmp/src/"
cp "$repo/docs/experiments/architects_llada_oracle_miss9_gh200b_plan_20260830.json" "$tmp/docs/experiments/"
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say 'waiting for LLaDA model copy on NFS'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test \"\$(stat -c %s '$model/model.safetensors')\" = '$model_bytes' &&
     test \"\$(sha256sum '$model/config.json' | awk '{print \$1}')\" = '$config_sha' &&
     test \"\$(sha256sum '$model/modeling_recursive.py' | awk '{print \$1}')\" = '$modeling_recursive_sha'"; then
    break
  fi
  sleep 20
done

say "waiting for exact CodeT5 TTT+AIRV predecessor to finish and restore production vLLM"
while true; do
  predecessor_state=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl is-active '$predecessor_unit' 2>/dev/null || true")
  if [[ "$predecessor_state" == active || "$predecessor_state" == activating || "$predecessor_state" == deactivating ]]; then
    sleep 60
    continue
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$predecessor_root/FAILED'"; then
    echo "CodeT5 predecessor failed; refusing automatic LLaDA handoff" >&2
    exit 31
  fi
  if [[ "$predecessor_state" == failed ]]; then
    echo "CodeT5 predecessor unit failed; refusing automatic LLaDA handoff" >&2
    exit 32
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
    set -Eeuo pipefail
    test -f '$predecessor_root/COMPLETE'
    ! pgrep -af '[r]un_codet5_large_holdout_ttt.py' | grep -q .
    test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  " || {
    echo "CodeT5 predecessor stopped without a complete restored handoff" >&2
    exit 33
  }
  break
done

say 'starting LLaDA oracle-miss9 generator on GH200B'
resources_mutated=true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_architects_llada_holdout.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=RuntimeMaxSec=14400 --property=TimeoutStopSec=120 /bin/bash '$launcher'
"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$eval_unit'; test ! -e '$remote_root/FAILED'"
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200b_architects_llada_oracle_miss9_20260830.sh"
trap - ERR
say "launched $eval_unit on $host"
