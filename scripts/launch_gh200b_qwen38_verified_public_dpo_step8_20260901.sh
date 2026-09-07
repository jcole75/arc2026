#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-dpo-step8-20260901
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_public_dpo_lora_step8_gh200b_20260901
trainer=$bundle/scripts/train_qwen38_verified_dpo_lora.py
helper=$bundle/scripts/train_qwen38_verified_teacher_mix_lora.py
plan=$bundle/docs/experiments/qwen38_verified_public_dpo_lora_step8_plan_20260901.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
mutation=/lambda/nfs/east-3/arc2026-drm/data/qwen38_verified_public_dpo_mutation_v1_20260901
brevity=/lambda/nfs/east-3/arc2026-drm/data/qwen38_verified_public_dpo_v4_20260901
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_transformer_code_micro_sft_r3_r8_step15_8k_retry2_gh200a_20260831/runtime-overlay
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4
expected_trainer_sha=e5ff2b0608861579e12dd323f1153de8054b9bdf57fc8b6f41e0a852b08973df
expected_helper_sha=ebcf3a717ec97633f399f309cdab46eb74ad2d0a90e8888197555f9ec7f30a5b
expected_plan_sha=c16507ebe9598443ea5ad988150833013530a3a4d28681c023049f0fb0063221
expected_mutation_manifest_sha=4a5ddf7567e0fa5ccc33fefa0be9dbfd34f1ca80dc563a2abefdf941a09dede8
expected_brevity_manifest_sha=1a1664041997fed57deec0f5094d7ca8fe44e687bb09b232caff8985d334f1b2
service_name=arc-gh200b-qwen38-verified-public-dpo-step8-20260901.service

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
[[ "$(sha256sum "$helper" | awk '{print $1}')" == "$expected_helper_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$mutation/SHA256SUMS" | awk '{print $1}')" == "$expected_mutation_manifest_sha" ]]
[[ "$(sha256sum "$brevity/SHA256SUMS" | awk '{print $1}')" == "$expected_brevity_manifest_sha" ]]
(cd "$mutation" && sha256sum -c --quiet SHA256SUMS)
(cd "$brevity" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null

mkdir -p "$root"
cp "$trainer" "$helper" "$plan" "$0" "$root/"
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

mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3 == "active" || $3 == "activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 ]]
[[ "${active_arc[0]}" == "$service_name" ]]

say "repeating exact CPU/tokenizer preflight before GPU handoff"
PYTHONPATH="$bundle/scripts:$overlay" "$python" -u "$trainer" \
  --model-path "$model" \
  --mutation-corpus "$mutation" \
  --brevity-corpus "$brevity" \
  --plan-path "$plan" \
  --output-dir "$root/adapter-step8" \
  --progress-path "$root/training_progress.json" \
  --preflight-only \
  2>&1 | tee "$root/preflight.log"
grep -F '"status": "PASS"' "$root/preflight.log" >/dev/null
grep -F '"training_pairs": 57' "$root/preflight.log" >/dev/null
grep -F '"validation_pairs": 13' "$root/preflight.log" >/dev/null
grep -F '"longest_tokens": 5034' "$root/preflight.log" >/dev/null

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
say "stopping only exact preserved zero-request container"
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

say "starting bounded eight-update task-disjoint LoRA-DPO gate"
set +e
PYTHONPATH="$bundle/scripts:$overlay" CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=300s 6900s \
  "$python" -u "$trainer" \
  --model-path "$model" \
  --mutation-corpus "$mutation" \
  --brevity-corpus "$brevity" \
  --plan-path "$plan" \
  --output-dir "$root/adapter-step8" \
  --progress-path "$root/training_progress.json" \
  2>&1 | tee "$root/train.log"
train_rc=${PIPESTATUS[0]}
set -e
[[ $train_rc -eq 0 ]]

"$python" - "$root" "$expected_plan_sha" "$expected_trainer_sha" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
plan_sha = sys.argv[2]
trainer_sha = sys.argv[3]
artifact = root / "adapter-step8"
receipt = json.loads((artifact / "training_receipt.json").read_text())
metrics = json.loads((artifact / "preference_metrics.json").read_text())
loss = json.loads((artifact / "loss.json").read_text())
assert receipt["status"] == metrics["status"] == loss["status"] == "complete"
assert receipt["plan_sha256"] == plan_sha
assert receipt["trainer_sha256"] == trainer_sha
assert receipt["hyperparameters"]["max_updates"] == 8
assert receipt["hyperparameters"]["gradient_accumulation_steps"] == 4
assert len(receipt["train_task_ids"]) == 52
assert len(receipt["validation_task_ids"]) == 13
assert not set(receipt["train_task_ids"]) & set(receipt["validation_task_ids"])
assert loss["summary"]["updates"] == 8
assert receipt["label_safety"]["arc_evaluation_labels_used"] is False
assert receipt["label_safety"]["holdout_query_labels_used"] is False
after = metrics["adapter_validation"]
promote = (
    after["reference_relative_accuracy"] >= 7 / 13
    and after["mean_reference_relative_margin"] > 0.0
)
decision = {
    "status": "complete",
    "decision": "PROMOTE_TO_MATCHED_ARC2_GATE" if promote else "REJECT_DPO_MECHANISM",
    "promotion_gate_passed": promote,
    "adapter_validation": after,
    "base_validation": metrics["base_validation"],
    "next_step": (
        "matched frozen base versus adapter K4 on the prior disjoint ARC2 panel"
        if promote
        else "do not run ARC2 evaluation or deploy this adapter"
    ),
}
(root / "PROMOTION_GATE.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
print(json.dumps(decision, sort_keys=True))
PY

restore_server
find "$root" -type f ! -name SHA256SUMS ! -name TRAINING_COMPLETE -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nplan_sha256=%s\ntrainer_sha256=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$expected_plan_sha" "$expected_trainer_sha" >"$root/TRAINING_COMPLETE"
say "DPO training gate complete, audited, and production server restored"
