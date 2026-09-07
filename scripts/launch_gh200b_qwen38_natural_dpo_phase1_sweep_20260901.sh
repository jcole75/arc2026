#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-natural-dpo-sweep-20260901
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_phase1_sweep_gh200b_20260901
trainer=$bundle/scripts/train_qwen38_natural_dpo_checkpoint_arm.py
helper=$bundle/scripts/train_qwen38_verified_teacher_mix_lora.py
plan=$bundle/docs/experiments/qwen38_natural_rollout_dpo_design_sweep_plan_20260901.json
corpus=/lambda/nfs/east-3/arc2026-drm/data/qwen38_natural_direct_dpo_authoritative144_20260901
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_transformer_code_micro_sft_r3_r8_step15_8k_retry2_gh200a_20260831/runtime-overlay
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4
expected_trainer_sha=6877f34d30fbde838398855b869afa4e98068a21682213c0ba43063bec31232b
expected_helper_sha=ebcf3a717ec97633f399f309cdab46eb74ad2d0a90e8888197555f9ec7f30a5b
expected_plan_sha=1cfec4dc5b5a1014f6b13876a9a4a819c170495b2da7b3325f34b4c6ad992fa7
expected_corpus_manifest_sha=0cb79d372248bed941464147c236e165d7afede283445cebe796f30ebe4a9b2a
service_name=arc-gh200b-qwen38-natural-dpo-phase1-sweep-20260901.service

server_stopped=false
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
server_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$expected_model" ]]
}
restore_server() {
  set +e
  if [[ "$server_stopped" == true ]]; then
    say 'restoring exact preserved vLLM container'
    sudo docker start "$container_name" >/dev/null
    for _ in $(seq 1 360); do
      if server_ready; then
        printf 'utc=%s\ncontainer=%s\nmodel=%s\n' "$(date -u +%FT%TZ)" "$container_name" "$expected_model" >"$root/SERVER_RESTORED"
        server_stopped=false
        set -e
        return 0
      fi
      sleep 2
    done
    set -e
    return 1
  fi
  set -e
}
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  restore_server || rc=97
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED"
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
[[ "$(sha256sum "$corpus/SHA256SUMS" | awk '{print $1}')" == "$expected_corpus_manifest_sha" ]]
(cd "$corpus" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null

mkdir -p "$root/preflight" "$root/arms"
cp "$trainer" "$helper" "$plan" "$0" "$root/"
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/STARTED"

actual_container_id=$(sudo docker inspect --format '{{.Id}}' "$container_name")
[[ "$actual_container_id" == "$expected_container_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container_name")" == true ]]
sudo docker inspect "$container_name" >"$root/preserved_container.inspect.json"
server_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')
[[ "$running" == 0 && "$waiting" == 0 ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]

run_arm() {
  local id=$1 loss=$2 beta=$3 lr=$4 rank=$5 mode=$6
  local output=$root/arms/$id
  local progress=$root/${id}_progress.json
  local -a command=(
    "$python" -u "$trainer"
    --model-path "$model"
    --corpus "$corpus"
    --expected-corpus-manifest-sha256 "$expected_corpus_manifest_sha"
    --plan-path "$plan"
    --arm-id "$id"
    --loss "$loss"
    --beta "$beta"
    --learning-rate "$lr"
    --lora-r "$rank"
    --checkpoints 4 8 16 32
    --output-dir "$output"
    --progress-path "$progress"
  )
  if [[ "$mode" == preflight ]]; then
    PYTHONPATH="$bundle/scripts:$overlay" "${command[@]}" --preflight-only 2>&1 | tee "$root/preflight/$id.log"
    grep -F '"status": "PASS"' "$root/preflight/$id.log" >/dev/null
    grep -F '"training_pairs": 28' "$root/preflight/$id.log" >/dev/null
    grep -F '"validation_pairs": 11' "$root/preflight/$id.log" >/dev/null
    grep -F '"longest_tokens": 4846' "$root/preflight/$id.log" >/dev/null
  else
    set +e
    PYTHONPATH="$bundle/scripts:$overlay" CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=300s 4500s \
      "${command[@]}" 2>&1 | tee "$root/$id.log"
    arm_rc=${PIPESTATUS[0]}
    set -e
    [[ $arm_rc -eq 0 ]]
    [[ -s "$output/COMPLETE" ]]
    for checkpoint in 4 8 16 32; do
      [[ -s "$output/checkpoint-$checkpoint/metrics.json" ]]
      [[ -s "$output/checkpoint-$checkpoint/adapter/adapter_model.safetensors" ]]
    done
  fi
}

arms=(
  'sum_base dpo_summed_logp 0.1 0.000005 8'
  'sum_beta003 dpo_summed_logp 0.03 0.000005 8'
  'sum_beta030 dpo_summed_logp 0.3 0.000005 8'
  'sum_lr1e6 dpo_summed_logp 0.1 0.000001 8'
  'sum_lr2e5 dpo_summed_logp 0.1 0.00002 8'
  'mean_token_base dpo_mean_token_logp 0.1 0.000005 8'
)
say 'running all six CPU/tokenizer preflights before GPU handoff'
for spec in "${arms[@]}"; do read -r id loss beta lr rank <<<"$spec"; run_arm "$id" "$loss" "$beta" "$lr" "$rank" preflight; done

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
say 'stopping only exact preserved zero-request vLLM container'
sudo docker stop --timeout 180 "$container_name" >/dev/null
server_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\n' "$(date -u +%FT%TZ)" "$container_name" "$actual_container_id" >"$root/HANDOFF_READY"

for spec in "${arms[@]}"; do
  read -r id loss beta lr rank <<<"$spec"
  say "starting checkpointed DPO arm $id"
  run_arm "$id" "$loss" "$beta" "$lr" "$rank" train
done

"$python" - "$root" <<'PY'
from pathlib import Path
import json
import math
import sys

root = Path(sys.argv[1])
rows = []
for arm in sorted((root / "arms").iterdir()):
    receipt = json.loads((arm / "training_receipt.json").read_text())
    assert receipt["status"] == "complete"
    for checkpoint in receipt["hyperparameters"]["checkpoints"]:
        metrics = json.loads((arm / f"checkpoint-{checkpoint}" / "metrics.json").read_text())
        after = metrics["adapter_validation"]
        base = metrics["base_validation"]
        row = {
            "arm_id": receipt["arm_id"],
            "checkpoint": checkpoint,
            "loss": receipt["hyperparameters"]["loss"],
            "beta": receipt["hyperparameters"]["beta"],
            "learning_rate": receipt["hyperparameters"]["learning_rate"],
            "lora_r": receipt["hyperparameters"]["lora_r"],
            "task_macro_policy_preference_accuracy": after["task_macro_policy_preference_accuracy"],
            "task_macro_reference_relative_accuracy": after["task_macro_reference_relative_accuracy"],
            "mean_reference_relative_margin": after["mean_reference_relative_margin"],
            "base_task_macro_policy_preference_accuracy": base["task_macro_policy_preference_accuracy"],
        }
        assert all(math.isfinite(value) for key, value in row.items() if isinstance(value, float))
        row["pair_gate"] = (
            row["task_macro_policy_preference_accuracy"] >= row["base_task_macro_policy_preference_accuracy"]
            and row["task_macro_reference_relative_accuracy"] >= 0.5
            and row["mean_reference_relative_margin"] > 0
        )
        rows.append(row)
ranked = sorted(
    rows,
    key=lambda row: (
        row["pair_gate"],
        row["task_macro_policy_preference_accuracy"],
        row["task_macro_reference_relative_accuracy"],
        row["mean_reference_relative_margin"],
        -row["checkpoint"],
    ),
    reverse=True,
)
promoted = [row for row in ranked if row["pair_gate"]][:3]
summary = {
    "status": "complete",
    "arms": 6,
    "checkpoints": 24,
    "rows": rows,
    "promoted_pair_level_candidates": promoted,
    "decision": "RUN_FIXED_GENERATION_GATE" if promoted else "NO_PAIR_LEVEL_PROMOTION",
    "mechanism_rejected": False,
    "reason": "Pair-level failure alone does not meet the preregistered mechanism-rejection threshold.",
}
(root / "SWEEP_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps({"decision": summary["decision"], "promoted": promoted}, sort_keys=True))
PY

restore_server
find "$root" -type f ! -name SHA256SUMS ! -name SWEEP_COMPLETE -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\ntrainer_sha256=%s\nplan_sha256=%s\ncorpus_manifest_sha256=%s\n' "$(date -u +%FT%TZ)" "$expected_trainer_sha" "$expected_plan_sha" "$expected_corpus_manifest_sha" >"$root/SWEEP_COMPLETE"
say 'natural DPO phase1 sweep complete, audited, and production server restored'
