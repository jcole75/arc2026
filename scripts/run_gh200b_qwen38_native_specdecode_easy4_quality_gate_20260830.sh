#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=/home/ubuntu/arc2026-staged/qwen38-native-specdecode-easy4-quality-gate-20260830
readonly root=/home/ubuntu/arc2026/eval_out/qwen38_native_specdecode_easy4_quality_gate_gh200b_20260830
readonly runtime_root=/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90
readonly server=$runtime_root/bin/llama-server
readonly base=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft=/home/ubuntu/models/qwen38-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly container=qwen38-nvfp4-opencode-taskgroup-c30
readonly alias=qwen38-native-spec-quality
readonly runner=$bundle/scripts/run_nvarc_opencode_fallback.py
readonly challenges=$bundle/inputs/easy4_challenges.json
readonly nvarc=$bundle/inputs/empty_nvarc.json
readonly selection=$bundle/selection.json
readonly task_ids=332f06d7,53fb4810,7666fa5d,8f215267
server_pids=()
completed=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

stop_servers() {
  local pid
  for pid in "${server_pids[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 90); do
    local alive=false
    for pid in "${server_pids[@]:-}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then alive=true; fi
    done
    [[ "$alive" == false ]] && break
    sleep 1
  done
  for pid in "${server_pids[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
  server_pids=()
}

restore_vllm() {
  stop_servers
  sudo docker start "$container" >/dev/null 2>&1 || true
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == qwen38-nvfp4 ]] && return 0
    fi
    sleep 10
  done
  return 1
}

on_exit() {
  local rc=$?
  set +e
  restore_vllm
  if [[ "$completed" != true && -d "$root" ]]; then
    printf 'exit_code=%s timestamp=%s\n' "$rc" "$(date -Is)" >"$root/FAILED"
  fi
  exit "$rc"
}
trap on_exit EXIT

selected_id=$(python3 - "$selection" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); s=d.get('selected')
if not s: raise SystemExit('no promoted synthetic candidate')
print(s['candidate_id'])
PY
)

launch_replicas() {
  local arm=$1 candidate=$2
  local arm_root=$root/$arm
  local -a spec_args
  case "$candidate" in
    mtp2) spec_args=(--spec-type draft-mtp --spec-draft-n-max 2) ;;
    mtp1) spec_args=(--spec-type draft-mtp --spec-draft-n-max 1) ;;
    dflash2_k4) spec_args=(--spec-type draft-dflash --spec-draft-model "$draft" --spec-draft-n-max 4 --spec-draft-ngl 999 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0) ;;
    dflash2_k7) spec_args=(--spec-type draft-dflash --spec-draft-model "$draft" --spec-draft-n-max 7 --spec-draft-ngl 999 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0) ;;
    *) printf 'unsupported candidate %s\n' "$candidate" >&2; return 2 ;;
  esac
  mkdir -p "$arm_root"
  cp "$bundle/dashboard_settings/$arm.json" "$arm_root/dashboard_settings.json"
  server_pids=()
  local idx port pid
  for idx in 1 2 3 4; do
    port=$((8000+idx))
    LD_LIBRARY_PATH="$runtime_root/bin" CUDA_VISIBLE_DEVICES=0 \
      "$server" --model "$base" --host 127.0.0.1 --port "$port" --alias "$alias" \
        --ctx-size 65536 --n-gpu-layers 999 --flash-attn on \
        --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
        --threads 4 --parallel 1 --cont-batching --temp 1.0 --top-p 0.95 --top-k 20 \
        --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja \
        --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
        --reasoning-budget 8192 --no-reasoning-preserve --metrics "${spec_args[@]}" \
        >"$arm_root/server-$idx.log" 2>&1 &
    pid=$!
    server_pids+=("$pid")
    printf '%s\n' "$pid" >"$arm_root/server-$idx.pid"
  done
  for idx in 1 2 3 4; do
    port=$((8000+idx)); pid=${server_pids[$((idx-1))]}
    local ready=false
    for _ in $(seq 1 180); do
      kill -0 "$pid" 2>/dev/null || return 3
      if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=true; break; fi
      sleep 5
    done
    [[ "$ready" == true ]]
    curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$arm_root/server-$idx.props.json"
    local memory
    memory=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | awk -F, -v p="$pid" '{gsub(/ /,"",$1);gsub(/ /,"",$2);if($1==p){print $2;found=1}} END{if(!found)exit 1}')
    [[ "$memory" =~ ^[0-9]+$ && "$memory" -le 23000 ]]
    printf '%s\n' "$memory" >"$arm_root/server-$idx.loaded_memory_mib.txt"
  done
}

run_eval() {
  local arm=$1 candidate=$2
  local arm_root=$root/$arm
  say "starting $arm evaluator with $candidate"
  printf 'candidate=%s\nstarted_at=%s\ntask_ids=%s\n' "$candidate" "$(date -Is)" "$task_ids" >"$arm_root/PROVENANCE_START.txt"
  set +e
  timeout --signal=TERM --kill-after=60 3300 env PYTHONPATH="$bundle" python3 -u "$runner" \
    --challenges "$challenges" --nvarc-submission "$nvarc" \
    --output "$arm_root/submission.json" --records-output "$arm_root/records.json" \
    --scratch-root "$arm_root/scratch" \
    --base-urls http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004 \
    --model-id "$alias" --opencode-variant xhigh --progressive-repair-opencode-variant xhigh \
    --context-size 65536 --output-limit 32768 --stage-timeout 2700 \
    --precommit-timeout 1800 --recovery-timeout 1 --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 --reconcile-timeout 900 \
    --precommit-reasoning-budget 8192 --precommit-output-limit 16384 \
    --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 --airv-mode single \
    --job-order challenge --concurrency 4 --deadline-seconds 3240 --final-buffer-seconds 60 \
    --allowed-task-ids "$task_ids" --prompt-only-test-inputs --stop-on-training-pass \
    --opencode-bin /home/ubuntu/.opencode/bin/opencode --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox --sandbox-network-mode isolated >"$arm_root/run.log" 2>&1 &
  local evaluator_pid=$!
  printf '%s\n' "$evaluator_pid" >"$arm_root/evaluator.pid"
  wait "$evaluator_pid"
  local rc=$?
  set -e
  printf '%s\n' "$rc" >"$arm_root/evaluator.exit_code.txt"
  [[ -s "$arm_root/records.json" ]]
  cp "$arm_root/records.json" "$arm_root/final.records.json"
  local idx port
  for idx in 1 2 3 4; do
    port=$((8000+idx))
    curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$arm_root/server-$idx.terminal.metrics.txt"
  done
  touch "$arm_root/COMPLETE"
  stop_servers
}

[[ ! -e "$root" ]]
mkdir -p "$root"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
printf '%s  %s\n' bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$base" | sha256sum -c -
printf '%s  %s\n' d3a1cffb6ad764ed3a3e513de43eff7af064de7ae4a393b2fa2d657a48fdce76 "$server" | sha256sum -c -
if [[ "$selected_id" == dflash2_* ]]; then
  printf '%s  %s\n' 1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd "$draft" | sha256sum -c -
fi
[[ "$(git -C /home/ubuntu/llama.cpp-dflash2-0b5be7e4 rev-parse HEAD)" == 0b5be7e4a25862bc2777d0c47eae18788a8c963a ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .; then
  printf 'another evaluator is active\n' >&2
  exit 1
fi
[[ "$(sudo docker inspect "$container" --format '{{.State.Running}}')" == true ]]
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
sudo docker stop -t 90 "$container" >/dev/null
for _ in $(seq 1 90); do pgrep -af '[V]LLM::EngineCore' | grep -q . || break; sleep 1; done
if pgrep -af '[V]LLM::EngineCore' | grep -q .; then
  printf 'vLLM engine did not drain\n' >&2
  exit 1
fi

cp "$selection" "$root/selection.json"
cp "$bundle/docs/experiments/qwen38_native_specdecode_easy4_quality_gate_gh200b_plan_20260830.json" "$root/"
launch_replicas control mtp2
run_eval control mtp2
sleep 5
launch_replicas challenger "$selected_id"
run_eval challenger "$selected_id"

touch "$root/RESULT_COMPLETE"
manifest=$(mktemp /tmp/qwen38-native-specdecode-quality-result-manifest.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "native speculative-decoding easy4 quality gate complete"
