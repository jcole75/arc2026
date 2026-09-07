#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-verified-teacher-mix-step15-20260831
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_teacher_mix_lora_step15_gh200b_20260831
trainer=$bundle/scripts/train_qwen38_verified_teacher_mix_lora.py
plan=$bundle/docs/experiments/qwen38_verified_teacher_mix_lora_step15_plan_20260831.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
synthetic=/lambda/nfs/east-3/arc2026-drm/data/transformer_code_sft_60k_nvidia514safe_v2_r3/package
release_contract=/lambda/nfs/east-3/arc2026-drm/data/transformer_code_sft_60k_nvidia514safe_v2_r3/release-contract
teacher=/lambda/nfs/east-3/arc2026-drm/data/qwen38_verified_public64_plus_pilot_rebuild1_20260831
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_transformer_code_micro_sft_r3_r8_step15_8k_retry2_gh200a_20260831/runtime-overlay
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4
expected_trainer_sha=ebcf3a717ec97633f399f309cdab46eb74ad2d0a90e8888197555f9ec7f30a5b
expected_plan_sha=888a084cdc17be33094531b30e46af9bac6493d8c08df2bb69afaa9d38b94317
expected_teacher_manifest_sha=523de770247999a256a6f71390eb5c551cbef52d1d6114bc6317b472d6ffe1bd

server_stopped=false

say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

server_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$expected_model" ]]
}

restore_server() {
  set +e
  if [[ "$server_stopped" == true ]]; then
    say "restoring exact preserved vLLM container"
    sudo docker start "$container_name" >/dev/null
    for _ in $(seq 1 300); do
      if server_ready; then
        printf 'utc=%s\ncontainer=%s\nmodel=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_name" "$expected_model" >"$root/SERVER_RESTORED"
        server_stopped=false
        set -e
        return 0
      fi
      sleep 2
    done
    say "ERROR: production server did not become healthy after restore"
    set -e
    return 1
  fi
  set -e
}

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  if ! restore_server; then
    rc=97
  fi
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" >"$root/FAILED"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -x "$python" && -d "$overlay" && -f "$model/SNAPSHOT_COMPLETE.json" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$teacher/SHA256SUMS" | awk '{print $1}')" == "$expected_teacher_manifest_sha" ]]
(cd "$teacher" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null

mkdir -p "$root"
cp "$trainer" "$plan" "$0" "$root/"
printf 'utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$root/STARTED"

actual_container_id=$(sudo docker inspect --format '{{.Id}}' "$container_name")
[[ "$actual_container_id" == "$expected_container_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container_name")" == true ]]
sudo docker inspect "$container_name" >"$root/preserved_container.inspect.json"
server_ready

metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')
[[ "$running" == 0 && "$waiting" == 0 ]]
say "repeating exact CPU/tokenizer preflight before GPU handoff"
PYTHONPATH="$overlay" "$python" -u "$trainer" \
  --model-path "$model" \
  --synthetic-dataset-dir "$synthetic" \
  --release-contract-dir "$release_contract" \
  --teacher-corpus-dir "$teacher" \
  --plan-path "$plan" \
  --output-dir "$root/adapter-step15" \
  --progress-path "$root/training_progress.json" \
  --preflight-only \
  2>&1 | tee "$root/preflight.log"
grep -F '"status": "PASS"' "$root/preflight.log" >/dev/null

mapfile -t active_arc < <(systemctl --user list-units --type=service --state=running --no-legend 'arc-*' | awk '{print $1}')
[[ ${#active_arc[@]} -eq 1 ]]
[[ "${active_arc[0]}" == "arc-gh200b-qwen38-verified-teacher-mix-step15-20260831.service" ]]
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"

say "stopping only exact preserved container after zero-request preflight"
sudo docker stop --timeout 180 "$container_name" >/dev/null
server_stopped=true
for _ in $(seq 1 180); do
  if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
    break
  fi
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$container_name" "$actual_container_id" >"$root/HANDOFF_READY"

say "starting bounded 15-update verified-teacher mixture"
set +e
PYTHONPATH="$overlay" CUDA_VISIBLE_DEVICES=0 "$python" -u "$trainer" \
  --model-path "$model" \
  --synthetic-dataset-dir "$synthetic" \
  --release-contract-dir "$release_contract" \
  --teacher-corpus-dir "$teacher" \
  --plan-path "$plan" \
  --output-dir "$root/adapter-step15" \
  --progress-path "$root/training_progress.json" \
  2>&1 | tee "$root/train.log"
train_rc=${PIPESTATUS[0]}
set -e
[[ $train_rc -eq 0 ]]

python3 - "$root" "$expected_plan_sha" "$expected_trainer_sha" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

root = Path(sys.argv[1])
plan_sha = sys.argv[2]
trainer_sha = sys.argv[3]
artifact = root / "adapter-step15"
receipt = json.loads((artifact / "training_receipt.json").read_text())
provenance = json.loads((artifact / "provenance.json").read_text())
loss = json.loads((artifact / "loss.json").read_text())
assert receipt["status"] == provenance["status"] == loss["status"] == "complete"
assert receipt["plan_sha256"] == provenance["plan_sha256"] == plan_sha
assert provenance["trainer_sha256"] == trainer_sha
assert receipt["hyperparameters"]["max_updates"] == 15
assert receipt["hyperparameters"]["gradient_accumulation_steps"] == 8
assert receipt["hyperparameters"]["teacher_microbatch_fraction"] == 0.5
assert receipt["hyperparameters"]["synthetic_microbatch_fraction"] == 0.5
assert loss["summary"]["updates"] == 15
assert loss["summary"]["source_microbatches"] == {"synthetic": 60, "teacher": 60}
assert receipt["probe"]["status"] == "ok"
assert receipt["probe"]["record_tokens"] == 7926
assert receipt["label_safety"]["arc_evaluation_labels_used"] is False
assert receipt["label_safety"]["holdout_query_labels_used"] is False
for relative in (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "training_receipt.json",
    "provenance.json",
    "loss.json",
):
    assert (artifact / relative).is_file(), relative
print("training artifact gate PASS")
PY

find "$root" -type f ! -name SHA256SUMS ! -name TRAINING_COMPLETE ! -name SERVER_RESTORED -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nplan_sha256=%s\ntrainer_sha256=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$expected_plan_sha" "$expected_trainer_sha" >"$root/TRAINING_COMPLETE"
say "training complete and hash-audited"
restore_server
