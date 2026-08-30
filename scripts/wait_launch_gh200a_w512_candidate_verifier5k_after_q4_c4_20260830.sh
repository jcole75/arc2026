#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_c4_dev15_gh200a_20260830
bundle_remote=${DRM_BUNDLE_REMOTE:-/home/ubuntu/arc2026-staged/w512-conjoint-verifier5k-v2-20260830}
remote_run=${DRM_RUN_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_gh200a_20260830}
train_seed=${DRM_TRAIN_SEED:-42}
train_steps=${DRM_TRAIN_STEPS:-5000}
experiment_plan=${DRM_EXPERIMENT_PLAN:-}
container=qwen38-opencode-precommit-fixed-c30
unit=${DRM_TRAIN_UNIT:-arc-gh200a-w512-conjoint-verifier5k-v2-20260830.service}
runner=$bundle_remote/drm/scripts/run_gh200a_w512_candidate_verifier5k_20260830.sh
source_checkpoint=$repo/drm/DenoisingRecursionModels/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c4/step_20000
source_sha=64c547518207382500d4dde2ff4e3bc347596c44906b2a594d1b551872cfdb87

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
[[ "$train_seed" =~ ^[0-9]+$ ]]
[[ "$train_steps" =~ ^[1-9][0-9]*$ ]]
stage=$(mktemp -d /tmp/w512-conjoint-verifier5k-v2-bundle.XXXXXX)
cleanup() { rm -rf -- "$stage"; }
trap cleanup EXIT

mkdir -p "$stage/drm" "$stage/source"
rsync -a --delete \
  --exclude='.git/' --exclude='data/' --exclude='checkpoints/' \
  --exclude='results/' --exclude='runs/' --exclude='wandb/' \
  --exclude='__pycache__/' --exclude='*.pyc' \
  "$repo/drm/DenoisingRecursionModels/" "$stage/drm/"
cp --reflink=auto "$source_checkpoint" "$stage/source/step_20000"
if [[ -n "$experiment_plan" ]]; then
  [[ -s "$experiment_plan" ]]
  cp --reflink=auto "$experiment_plan" "$stage/experiment_plan.json"
fi
echo "$source_sha  $stage/source/step_20000" | sha256sum -c --quiet
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$bundle_remote' && test ! -e '$remote_run' && mkdir -p '$bundle_remote'"
rsync -a --checksum "$stage/" "$host:$bundle_remote/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS"
say 'conjoint-verifier v2 bundle and exact W512-C4 source staged on A'

while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
say 'Q4 c4 predecessor is audited; checking exclusive handoff'

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_run'
  cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS
  test \"\$(sha256sum '$bundle_remote/source/step_20000' | awk '{print \$1}')\" = '$source_sha'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[p]retrain.py|[f]inetune_checkpoint.py|[e]valuate_checkpoint.py' | grep -q .
  container_running=\$(sudo docker inspect '$container' --format '{{.State.Running}}')
  if test \"\$container_running\" = true; then
    curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
    test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
    sudo docker stop -t 90 '$container'
  else
    test \"\$container_running\" = false
  fi
  for _ in \$(seq 1 120); do
    if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then break; fi
    sleep 1
  done
  ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'
  sudo systemd-run --unit='$unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=120 --working-directory='$bundle_remote/drm' \
    --setenv=DRM_BUNDLE='$bundle_remote' --setenv=DRM_RUN_ROOT='$remote_run' \
    --setenv=DRM_TRAIN_SEED='$train_seed' --setenv=DRM_TRAIN_STEPS='$train_steps' \
    /bin/bash '$runner'
"

for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_run/TRAINING_STARTED'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_run/FAILED'"; then
    ssh -o BatchMode=yes "$host" "sudo docker start '$container' >/dev/null 2>&1 || true"
    exit 13
  fi
  sleep 5
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$unit'; test -f '$remote_run/TRAINING_STARTED'; test ! -e '$remote_run/FAILED'"
say "launched conjoint verifier-only training as $unit"
