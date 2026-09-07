#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-natural-dpo-sweep-20260901
sweep=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_phase1_sweep_gh200b_20260901
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901
plan=$bundle/docs/experiments/qwen38_natural_dpo_fixed_generation_gate24_plan_20260901.json
runner=$bundle/scripts/run_arc2_direct_code_generation_only_v1.py
runner_support=$bundle/scripts/run_arc2_direct_code_screen_v1.py
challenges=$bundle/data/arc-agi-2_training_challenges.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
expected_plan_sha=e5d04b49abdd30ee48962acea27fde44ac59044efbf4ec84acc955e2954284a7
expected_runner_sha=1cda9abc5695670e11f50e6fb1ec1c5003416d6d03aa2bc5635ccb1879a28934
expected_support_sha=8f4a5da9abb3f17900da23a90804ebdd510df86beb2318ec0407be11def5029b
expected_challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5
expected_sweep_plan_sha=1cfec4dc5b5a1014f6b13876a9a4a819c170495b2da7b3325f34b4c6ad992fa7
service_name=arc-gh200b-qwen38-natural-dpo-generation-gate24-20260901.service

production_stopped=false
evaluation=
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
}
stop_evaluation() {
  set +e
  if [[ -n "$evaluation" ]] && sudo docker inspect "$evaluation" >/dev/null 2>&1; then
    sudo docker stop --timeout 180 "$evaluation" >/dev/null 2>&1 || true
    sudo docker rm "$evaluation" >/dev/null 2>&1 || true
  fi
  evaluation=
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
cp "$plan" "$runner" "$runner_support" "$0" "$root/"
printf 'utc=%s\nstate=waiting_for_phase1\n' "$(date -u +%FT%TZ)" >"$root/QUEUED"

say 'waiting for audited phase1 terminal and restored production server'
while true; do
  if [[ -s "$sweep/SWEEP_COMPLETE" ]] && ! systemctl is-active --quiet arc-gh200b-qwen38-natural-dpo-phase1-sweep-20260901.service; then
    [[ -s "$sweep/SERVER_RESTORED" ]]
    break
  fi
  if [[ -s "$sweep/FAILED" ]] && ! systemctl is-active --quiet arc-gh200b-qwen38-natural-dpo-phase1-sweep-20260901.service; then
    printf 'utc=%s\nreason=phase1_failed\n' "$(date -u +%FT%TZ)" >"$root/DEPENDENCY_FAILED"
    exit 20
  fi
  sleep 30
done

[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$runner_support" | awk '{print $1}')" == "$expected_support_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$sweep/qwen38_natural_rollout_dpo_design_sweep_plan_20260901.json" | awk '{print $1}')" == "$expected_sweep_plan_sha" ]]
(cd "$sweep" && sha256sum -c --quiet SHA256SUMS)
python3 -m json.tool "$sweep/SWEEP_SUMMARY.json" >/dev/null
python3 -m json.tool "$plan" >/dev/null

mapfile -t candidates < <(python3 - "$sweep/SWEEP_SUMMARY.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d['status']=='complete' and d['mechanism_rejected'] is False
for row in d['promoted_pair_level_candidates'][:3]:
    assert row['pair_gate'] is True
    print(f"{row['arm_id']} {int(row['checkpoint'])}")
PY
)
if [[ ${#candidates[@]} -eq 0 ]]; then
  printf 'utc=%s\nreason=no_pair_level_candidate\n' "$(date -u +%FT%TZ)" >"$root/NO_CANDIDATE"
  printf 'utc=%s\nstatus=complete_no_candidate\n' "$(date -u +%FT%TZ)" >"$root/REMOTE_GENERATION_COMPLETE"
  exit 0
fi
printf '%s\n' "${candidates[@]}" >"$root/selected_candidates.txt"

[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]

readarray -t panel_values < <(python3 - "$plan" <<'PY'
import json
import sys

task_ids = list(map(str, json.load(open(sys.argv[1]))["panel"]["task_ids"]))
assert len(task_ids) == 24 and len(set(task_ids)) == 24
print(",".join(task_ids))
print(len(task_ids))
PY
)
task_ids=${panel_values[0]}
[[ "${panel_values[1]}" == 24 ]]
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
sudo docker inspect "$production" >"$root/production_container.inspect.json"
say 'stopping exact zero-request production server for generation gate'
sudo docker stop --timeout 180 "$production" >/dev/null
production_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/HANDOFF_READY"

run_generation() {
  local model_id=$1 output=$2
  [[ ! -e "$output" ]]
  PYTHONPATH="$bundle/scripts" "$python" -u "$runner" \
    --challenges "$challenges" --task-ids "$task_ids" \
    --base-url http://127.0.0.1:8000 --model "$model_id" --output-dir "$output" \
    --samples-per-task 4 --concurrency 16 --max-tokens 7936 --seed 20263901 \
    --request-timeout 900 --request-retries 2
  [[ "$(wc -l <"$output/generation_attempts.jsonl")" == 96 ]]
  [[ -s "$output/GENERATION_COMPLETE" ]]
}

base_done=false
index=0
for selected in "${candidates[@]}"; do
  read -r arm checkpoint <<<"$selected"
  adapter=$sweep/arms/$arm/checkpoint-$checkpoint/adapter
  [[ -s "$adapter/adapter_model.safetensors" && -s "$adapter/adapter_config.json" ]]
  adapter_id=dpo_${arm}_s${checkpoint}
  evaluation=qwen38-natural-dpo-gate-${index}-20260901
  command=(sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
    -v "$model:/models/Qwen3.8-27B:ro" -v "$adapter:/models/adapter:ro" "$image"
    --model /models/Qwen3.8-27B --dtype bfloat16 --served-model-name qwen38-dpo-base
    --enable-lora --lora-modules "$adapter_id=/models/adapter" --max-lora-rank 8 --max-loras 1
    --max-model-len 16384 --max-num-seqs 16 --max-num-batched-tokens 16384
    --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
    --reasoning-parser qwen3 --language-model-only)
  printf '%q ' "${command[@]}" >"$root/server_${index}_command.txt"; printf '\n' >>"$root/server_${index}_command.txt"
  "${command[@]}" >"$root/server_${index}_container.id"
  for _ in $(seq 1 600); do
    if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation" 2>/dev/null || true)" != true ]]; then
      sudo docker logs "$evaluation" >"$root/server_${index}.log" 2>&1 || true
      exit 31
    fi
    if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      models=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models)
      if python3 -c 'import json,sys; ids={r["id"] for r in json.load(sys.stdin)["data"]}; assert set(sys.argv[1:]).issubset(ids),ids' qwen38-dpo-base "$adapter_id" <<<"$models"; then break; fi
    fi
    sleep 2
  done
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  sudo docker inspect "$evaluation" >"$root/server_${index}.ready.inspect.json"
  if [[ "$base_done" == false ]]; then
    say 'running frozen base generation control'
    run_generation qwen38-dpo-base "$root/generation_base"
    base_done=true
  fi
  say "running candidate generation $adapter_id"
  run_generation "$adapter_id" "$root/generation_${arm}_step${checkpoint}"
  stop_evaluation
  index=$((index + 1))
done

restore_production
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_GENERATION_COMPLETE -printf '%P\0' | sort -z | while IFS= read -r -d '' p; do
  sha256sum "$root/$p" | sed "s#  $root/#  #"
done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\ncandidates=%s\n' "$(date -u +%FT%TZ)" "${#candidates[@]}" >"$root/REMOTE_GENERATION_COMPLETE"
say 'remote label-blind generation gate complete and production server restored'
