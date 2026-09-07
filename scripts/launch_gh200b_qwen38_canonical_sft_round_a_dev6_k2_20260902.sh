#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-canonical-sft-round-a-retry2-20260902
sweep=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft29_checkpoint_sweep_gh200b_20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_round_a_dev6_k2_gh200b_20260902
plan=$bundle/docs/qwen38_canonical_sft_round_a_dev6_k2_plan_20260902.json
selection_plan=$bundle/docs/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902.json
runner=$bundle/scripts/run_arc2_direct_code_generation_only_v1.py
support=$bundle/scripts/run_arc2_direct_code_screen_v1.py
challenges=$bundle/data/arc-agi-2_training_challenges.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
evaluation=qwen38-canonical-sft-round-a-20260902
training_service=arc-gh200b-qwen38-canonical-sft29-sweep-20260902.service
service_name=arc-gh200b-qwen38-canonical-sft-round-a-dev6-k2-20260902.service
expected_plan_sha=40a3f32f3af3474fe44108ebdf43c80ba925d9312fa0bc5aa201b46b9ff7113d
expected_selection_plan_sha=ac5f7d4060bebcd25036d874bd87ca5800dc50d58fb66a2757d875a31a29f9fa
expected_runner_sha=1cda9abc5695670e11f50e6fb1ec1c5003416d6d03aa2bc5635ccb1879a28934
expected_support_sha=8f4a5da9abb3f17900da23a90804ebdd510df86beb2318ec0407be11def5029b
expected_challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5

production_stopped=false
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
}
stop_evaluation() {
  set +e
  if sudo docker inspect "$evaluation" >/dev/null 2>&1; then
    sudo docker stop --timeout 180 "$evaluation" >/dev/null 2>&1 || true
    sudo docker rm "$evaluation" >/dev/null 2>&1 || true
  fi
  set -e
}
restore_production() {
  set +e
  stop_evaluation
  if [[ "$production_stopped" == true ]]; then
    sudo docker start "$production" >/dev/null
    for _ in $(seq 1 360); do
      if production_ready; then
        printf 'utc=%s\ncontainer=%s\n' "$(date -u +%FT%TZ)" "$production" >"$root/SERVER_RESTORED"
        production_stopped=false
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
  restore_production || rc=97
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
mkdir -p "$root"
cp "$plan" "$selection_plan" "$runner" "$support" "$0" "$root/"
printf 'utc=%s\nstate=waiting_for_sft_audit\n' "$(date -u +%FT%TZ)" >"$root/QUEUED"

say 'waiting for canonical SFT terminal, restored production, and controller audit'
while true; do
  if [[ -s "$sweep/SWEEP_COMPLETE" && -s "$sweep/SERVER_RESTORED" && -s "$sweep/LOCAL_AUDIT_COMPLETE" ]] &&
    ! systemctl is-active --quiet "$training_service"; then
    break
  fi
  if [[ -s "$sweep/FAILED" ]] && ! systemctl is-active --quiet "$training_service"; then
    printf 'utc=%s\nreason=sft_sweep_failed\n' "$(date -u +%FT%TZ)" >"$root/DEPENDENCY_FAILED"
    exit 20
  fi
  sleep 30
done

[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$selection_plan" | awk '{print $1}')" == "$expected_selection_plan_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$support" | awk '{print $1}')" == "$expected_support_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
(cd "$sweep" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null
python3 -m json.tool "$selection_plan" >/dev/null

readarray -t plan_values < <(python3 - "$plan" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
ids=list(map(str,p['panel']['task_ids']))
assert len(ids)==6 and len(set(ids))==6
assert p['generation']['samples_per_task']==2
assert p['generation']['expected_total_requests']==156
print(','.join(ids))
for family in p['arms']['adapter_families']:
    for checkpoint in family['checkpoints']:
        print(f"{family['arm_id']} {int(checkpoint)}")
PY
)
task_ids=${plan_values[0]}
adapters=("${plan_values[@]:1}")
[[ ${#adapters[@]} -eq 12 ]]
for spec in "${adapters[@]}"; do
  read -r arm checkpoint <<<"$spec"
  adapter="$sweep/arms/$arm/checkpoint-$checkpoint/adapter"
  [[ -s "$adapter/adapter_model.safetensors" && -s "$adapter/adapter_config.json" ]]
done

[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
sudo docker inspect "$production" | tee "$root/production_container.inspect.json" >/dev/null
say 'stopping exact zero-request production server for Round A'
sudo docker stop --timeout 180 "$production" >/dev/null
production_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/HANDOFF_READY"

server=(sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
  -v "$model:/models/Qwen3.8-27B:ro" -v "$sweep:/models/sweep:ro" "$image"
  --model /models/Qwen3.8-27B --dtype bfloat16 --served-model-name qwen38-sft-base
  --enable-lora --max-lora-rank 8 --max-loras 1 --max-cpu-loras 12
  --max-model-len 16384 --max-num-seqs 16 --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3 --language-model-only)
server+=(--lora-modules)
for spec in "${adapters[@]}"; do
  read -r arm checkpoint <<<"$spec"
  server+=("${arm}_s${checkpoint}=/models/sweep/arms/$arm/checkpoint-$checkpoint/adapter")
done
printf '%q ' "${server[@]}" >"$root/server_command.txt"; printf '\n' >>"$root/server_command.txt"
"${server[@]}" >"$root/server_container.id"
for _ in $(seq 1 600); do
  if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation" 2>/dev/null || true)" != true ]]; then
    sudo docker logs "$evaluation" 2>&1 | tee "$root/server.log" >/dev/null || true
    exit 31
  fi
  if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    models_json=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models)
    printf '%s\n' "$models_json" >"$root/server_models.json"
    if python3 - "$plan" "$root/server_models.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
expected={'qwen38-sft-base'}
for family in p['arms']['adapter_families']:
    expected.update(f"{family['arm_id']}_s{int(step)}" for step in family['checkpoints'])
seen={row['id'] for row in json.load(open(sys.argv[2]))['data']}
assert expected <= seen,(expected-seen)
PY
    then break; fi
  fi
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
sudo docker inspect "$evaluation" | tee "$root/server_ready.inspect.json" >/dev/null
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_server_ready.csv"

run_generation() {
  local model_id=$1 output=$2
  [[ ! -e "$output" ]]
  PYTHONPATH="$bundle/scripts" "$python" -u "$runner" \
    --challenges "$challenges" --task-ids "$task_ids" \
    --base-url http://127.0.0.1:8000 --model "$model_id" --output-dir "$output" \
    --samples-per-task 2 --concurrency 16 --max-tokens 7936 --seed 20264902 \
    --request-timeout 900 --request-retries 2
  [[ "$(wc -l <"$output/generation_attempts.jsonl")" == 12 ]]
  [[ -s "$output/GENERATION_COMPLETE" ]]
}

say 'running frozen base Round-A control'
run_generation qwen38-sft-base "$root/generation_base"
for spec in "${adapters[@]}"; do
  read -r arm checkpoint <<<"$spec"
  say "running Round-A candidate ${arm}_s${checkpoint}"
  run_generation "${arm}_s${checkpoint}" "$root/generation_${arm}_step${checkpoint}"
done

restore_production
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_GENERATION_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$root/$path" | sed "s#  $root/#  #"; done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\narms=13\nrequests=156\n' "$(date -u +%FT%TZ)" >"$root/REMOTE_GENERATION_COMPLETE"
say 'Round-A label-blind generation complete and production server restored'
