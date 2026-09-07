#!/usr/bin/env bash
set -Eeuo pipefail

training=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_teacher_mix_lora_step15_gh200b_20260831
adapter=$training/adapter-step15/adapter
root=${QWEN38_TEACHER_MIX_EVAL_ROOT:-/home/ubuntu/arc2026/eval_out/qwen38_verified_teacher_mix_step15_matched8_server_20260831}
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
evaluation=${QWEN38_TEACHER_MIX_EVAL_CONTAINER:-qwen38-verified-teacher-mix-step15-matched8-c8-20260831}
allowed_unit=${QWEN38_TEACHER_MIX_EVAL_UNIT:-arc-gh200b-qwen38-verified-teacher-mix-step15-eval-server-20260831.service}
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
base_model=qwen38-transformer-code-base
adapter_model=teacher_mix_step15
production_stopped=false

say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
}

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  if sudo docker inspect "$evaluation" >/dev/null 2>&1; then
    sudo docker rm -f "$evaluation" >/dev/null 2>&1 || true
  fi
  if [[ "$production_stopped" == true ]]; then
    sudo docker start "$production" >/dev/null 2>&1 || true
    restored=false
    for _ in $(seq 1 300); do
      if production_ready; then
        restored=true
        break
      fi
      sleep 2
    done
    if [[ "$restored" == true ]]; then
      printf 'utc=%s\ncontainer=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$production" >"$root/SERVER_RESTORED"
      production_stopped=false
    else
      printf 'utc=%s\nreason=production_restore_failed\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$root/ROLLBACK_FAILED"
      rc=97
    fi
  fi
  if [[ $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$root" ]]
[[ -f "$training/TRAINING_COMPLETE" && -f "$training/SERVER_RESTORED" ]]
[[ -f "$adapter/adapter_model.safetensors" && -f "$adapter/adapter_config.json" ]]
python3 - "$training" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
receipt = json.loads((root / "adapter-step15/training_receipt.json").read_text())
provenance = json.loads((root / "adapter-step15/provenance.json").read_text())
assert receipt["status"] == provenance["status"] == "complete"
assert receipt["hyperparameters"]["max_updates"] == 15
assert receipt["hyperparameters"]["teacher_microbatch_fraction"] == 0.5
assert receipt["hyperparameters"]["synthetic_microbatch_fraction"] == 0.5
assert receipt["label_safety"]["arc_evaluation_labels_used"] is False
assert receipt["label_safety"]["holdout_query_labels_used"] is False
PY

mkdir -p "$root"
cp "$0" "$root/"
# The redirection intentionally runs as ubuntu; the destination is ubuntu-owned.
# shellcheck disable=SC2024
sudo docker inspect "$production" >"$root/production_container.inspect.json"
[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')" == 0 ]]
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')" == 0 ]]
mapfile -t active_arc < <(systemctl --user list-units --type=service --state=running --no-legend 'arc-*' | awk '{print $1}')
[[ ${#active_arc[@]} -eq 1 ]]
[[ "${active_arc[0]}" == "$allowed_unit" ]]

sha256sum "$adapter/adapter_model.safetensors" "$adapter/adapter_config.json" >"$root/adapter_identity.sha256"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
say "stopping exact production container for matched BF16 adapter evaluation"
sudo docker stop --timeout 180 "$production" >/dev/null
production_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]

command=(
  sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
  -v /lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829:/models/Qwen3.8-27B:ro
  -v "$adapter:/models/teacher_mix_step15:ro"
  "$image"
  --model /models/Qwen3.8-27B
  --dtype bfloat16
  --served-model-name "$base_model"
  --enable-lora
  --lora-modules "$adapter_model=/models/teacher_mix_step15"
  --max-lora-rank 8
  --max-loras 1
  --max-model-len 16384
  --max-num-seqs 8
  --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.95
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
  --language-model-only
)
printf '%q ' "${command[@]}" >"$root/server_command.txt"
printf '\n' >>"$root/server_command.txt"
"${command[@]}" >"$root/evaluation_container.id"

for _ in $(seq 1 600); do
  if ! sudo docker inspect "$evaluation" >/dev/null 2>&1; then
    break
  fi
  if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation")" != true ]]; then
    # shellcheck disable=SC2024
    sudo docker logs "$evaluation" >"$root/server.log" 2>&1 || true
    exit 31
  fi
  if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    models=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models)
    if python3 -c 'import json,sys; base,adapter=sys.argv[1:]; ids={row["id"] for row in json.load(sys.stdin)["data"]}; assert {base,adapter}.issubset(ids), ids' "$base_model" "$adapter_model" <<<"$models"
    then
      break
    fi
  fi
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
# shellcheck disable=SC2024
sudo docker inspect "$evaluation" >"$root/evaluation_container.ready.inspect.json"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_server_ready.csv"
printf 'utc=%s\nbase=%s\nadapter=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$base_model" "$adapter_model" >"$root/SERVER_READY"
say "matched BF16 adapter server ready"

while [[ ! -e "$root/HANDOFF_DONE" ]]; do
  [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation")" == true ]]
  sleep 5
done
say "handoff done marker received; restoring production"
