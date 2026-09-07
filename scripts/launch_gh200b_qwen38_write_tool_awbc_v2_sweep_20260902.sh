#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902
trainer=$bundle/scripts/train_qwen38_opencode_verifier_awbc_checkpoint_arm.py
helper=$bundle/scripts/train_qwen38_verified_teacher_mix_lora.py
plan=$bundle/docs/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_20260902.json
corpus=$bundle/corpus
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=$bundle/runtime-overlay
container_name=qwen38-nvfp4-opencode-taskgroup-c30
expected_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_model=qwen38-nvfp4
expected_model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962
expected_trainer_sha=29ba37672c4c4f85a6e39cb77ed90f034ed4a336d86946e2500c1af5c0769fed
expected_helper_sha=ebcf3a717ec97633f399f309cdab46eb74ad2d0a90e8888197555f9ec7f30a5b
expected_plan_sha=ab4f9344a63a7e34871789d56097457b5c6ae18e6400517d15dd850ee09c1f49
expected_corpus_manifest_sha=312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be
expected_jinja_wheel_sha=85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67
service_name=arc-gh200b-qwen38-write-tool-awbc-v2-sweep-20260902.service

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
        printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\nmodel=%s\n' \
          "$(date -u +%FT%TZ)" "$container_name" "$expected_container_id" "$expected_model" \
          >"$root/SERVER_RESTORED"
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
[[ "$(sha256sum "$model/SNAPSHOT_COMPLETE.json" | awk '{print $1}')" == "$expected_model_marker_sha" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$helper" | awk '{print $1}')" == "$expected_helper_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$corpus/SHA256SUMS" | awk '{print $1}')" == "$expected_corpus_manifest_sha" ]]
[[ "$(sha256sum "$bundle/wheels/jinja2-3.1.6-py3-none-any.whl" | awk '{print $1}')" == "$expected_jinja_wheel_sha" ]]
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
(cd "$corpus" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null
[[ "$(PYTHONPATH="$overlay" "$python" -c 'import jinja2; print(jinja2.__version__)')" == 3.1.6 ]]

mkdir -p "$root/preflight" "$root/arms"
cp "$trainer" "$helper" "$plan" "$0" "$bundle/STAGING_RECEIPT.json" \
  "$bundle/STAGE_SHA256SUMS" "$root/"
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/STARTED"

actual_container_id=$(sudo docker inspect --format '{{.Id}}' "$container_name")
[[ "$actual_container_id" == "$expected_container_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$container_name")" == true ]]
sudo docker inspect "$container_name" | tee "$root/preserved_container.inspect.json" >/dev/null
server_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {sum+=$NF} END {print sum+0}')
waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/ {sum+=$NF} END {print sum+0}')
[[ "$running" == 0 && "$waiting" == 0 ]]
mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3=="active" || $3=="activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]

run_arm() {
  local id=$1 lr=$2 rank=$3 mode=$4
  local output=$root/arms/$id
  local progress=$root/${id}_progress.json
  local -a command=(
    "$python" -u "$trainer"
    --model-path "$model"
    --corpus "$corpus"
    --expected-corpus-manifest-sha256 "$expected_corpus_manifest_sha"
    --plan-path "$plan"
    --arm-id "$id"
    --learning-rate "$lr"
    --lora-r "$rank"
    --weight-decay 0.0
    --checkpoints 4 8 16 32
    --output-dir "$output"
    --progress-path "$progress"
    --trust-remote-code
  )
  if [[ "$mode" == preflight ]]; then
    PYTHONPATH="$overlay:$bundle/scripts" "${command[@]}" --preflight-only \
      2>&1 | tee "$root/preflight/$id.log"
    grep -F '"status": "PASS"' "$root/preflight/$id.log" >/dev/null
    grep -F '"training_tasks": 14' "$root/preflight/$id.log" >/dev/null
    grep -F '"validation_tasks": 4' "$root/preflight/$id.log" >/dev/null
    grep -F '"longest_tokens": 5150' "$root/preflight/$id.log" >/dev/null
    grep -F '"longest_assistant_tokens": 1688' "$root/preflight/$id.log" >/dev/null
  else
    set +e
    PYTHONPATH="$overlay:$bundle/scripts" CUDA_VISIBLE_DEVICES=0 \
      timeout --signal=TERM --kill-after=300s 9600s "${command[@]}" \
      2>&1 | tee "$root/$id.log"
    arm_rc=${PIPESTATUS[0]}
    set -e
    [[ $arm_rc -eq 0 && -s "$output/COMPLETE" ]]
    for checkpoint in 4 8 16 32; do
      [[ -s "$output/checkpoint-$checkpoint/metrics.json" ]]
      [[ -s "$output/checkpoint-$checkpoint/adapter/adapter_model.safetensors" ]]
    done
  fi
}

arms=(
  'write_awbc_lr1e6 0.000001 8'
  'write_awbc_lr5e6 0.000005 8'
  'write_awbc_lr2e5 0.00002 8'
)
say 'running all CPU/tokenizer preflights before GPU handoff'
for spec in "${arms[@]}"; do
  read -r id lr rank <<<"$spec"
  run_arm "$id" "$lr" "$rank" preflight
done

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv,noheader >"$root/gpu_before_handoff.csv"
say 'stopping only exact preserved zero-request vLLM container'
server_stopped=true
sudo docker stop --timeout 180 "$container_name" >/dev/null
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\n' \
  "$(date -u +%FT%TZ)" "$container_name" "$actual_container_id" >"$root/HANDOFF_READY"

for spec in "${arms[@]}"; do
  read -r id lr rank <<<"$spec"
  say "starting checkpointed native write-tool AWBC arm $id"
  run_arm "$id" "$lr" "$rank" train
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
    assert receipt["corpus_objective"] == "native_write_tool_verifier_advantage_weighted_behavior_cloning"
    for checkpoint in receipt["hyperparameters"]["checkpoints"]:
        metrics = json.loads((arm / f"checkpoint-{checkpoint}" / "metrics.json").read_text())
        base = float(metrics["base_validation"]["mean_assistant_cross_entropy"])
        after = float(metrics["adapter_validation"]["mean_assistant_cross_entropy"])
        weighted = float(metrics["adapter_validation"]["advantage_weighted_assistant_cross_entropy"])
        assert math.isfinite(base) and math.isfinite(after) and math.isfinite(weighted)
        rows.append({
            "arm_id": receipt["arm_id"],
            "checkpoint": checkpoint,
            "learning_rate": receipt["hyperparameters"]["learning_rate"],
            "base_validation_cross_entropy": base,
            "adapter_validation_cross_entropy": after,
            "adapter_weighted_validation_cross_entropy": weighted,
            "relative_validation_cross_entropy": after / base,
            "diagnostic_only": True,
        })
ranked = sorted(rows, key=lambda row: (
    row["adapter_weighted_validation_cross_entropy"],
    row["adapter_validation_cross_entropy"],
    row["checkpoint"],
))
summary = {
    "status": "complete",
    "arms": 3,
    "checkpoints": 12,
    "rows": rows,
    "diagnostic_ranking": ranked,
    "decision": "REQUIRE_FRESH_NATIVE_WRITE_GENERATION_GATE",
    "promotion": False,
    "reason": "Validation cross-entropy is diagnostic and cannot promote an AWBC checkpoint.",
}
(root / "SWEEP_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY

restore_server
find "$root" -type f ! -name SHA256SUMS ! -name SWEEP_COMPLETE -print0 |
  sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\ntrainer_sha256=%s\nplan_sha256=%s\ncorpus_manifest_sha256=%s\n' \
  "$(date -u +%FT%TZ)" "$expected_trainer_sha" "$expected_plan_sha" \
  "$expected_corpus_manifest_sha" >"$root/SWEEP_COMPLETE"
say 'write-tool AWBC v2 sweep complete, checksum sealed, and production server restored'
