#!/usr/bin/env bash
set -Eeuo pipefail

predecessor=${AWBC_PREDECESSOR_SERVICE:-arc-gh200b-qwen38-canonical-sft-holdout15-confirm-20260902.service}
queue_service=${AWBC_QUEUE_SERVICE:-arc-gh200b-qwen38-write-tool-awbc-v2-after-holdout15-20260902.service}
holdout_root=${AWBC_DEPENDENCY_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_holdout15_confirm_c8_gh200b_20260902}
awbc_bundle=/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902
awbc_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
say "waiting for predecessor service $predecessor"
for _ in $(seq 1 2160); do
  predecessor_state=$(systemctl show "$predecessor" -p ActiveState --value)
  if [[ "$predecessor_state" != active && "$predecessor_state" != activating ]]; then
    break
  fi
  sleep 5
done
[[ "$(systemctl show "$predecessor" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$predecessor" -p Result --value)" == success ]]
[[ ! -e "$awbc_root" ]]
(cd "$awbc_bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
(cd "$awbc_bundle" && sha256sum -c --quiet AWBC_QUEUE_SHA256SUMS_20260902)

say 'waiting for the controller-only holdout audit marker'
for _ in $(seq 1 720); do
  [[ ! -e "$holdout_root/FAILED" ]]
  if [[ -s "$holdout_root/REMOTE_GENERATION_COMPLETE" &&
        -s "$holdout_root/SERVER_RESTORED" &&
        -s "$holdout_root/LOCAL_AUDIT_COMPLETE" ]]; then
    break
  fi
  sleep 5
done
[[ -s "$holdout_root/REMOTE_GENERATION_COMPLETE" ]]
[[ -s "$holdout_root/SERVER_RESTORED" ]]
[[ -s "$holdout_root/LOCAL_AUDIT_COMPLETE" ]]
[[ ! -e "$holdout_root/FAILED" ]]

actual_container_id=$(sudo docker inspect --format '{{.Id}}' "$container_name")
[[ "$actual_container_id" == "$expected_container_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container_name")" == true ]]
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$expected_model" ]]
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')
[[ "$running" == 0 && "$waiting" == 0 ]]

mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3=="active" || $3=="activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$queue_service" ]]

(cd "$awbc_bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
(cd "$awbc_bundle" && sha256sum -c --quiet AWBC_QUEUE_SHA256SUMS_20260902)
[[ ! -e "$awbc_root" ]]
say 'holdout audit and idle production ownership verified; releasing AWBC successor'
