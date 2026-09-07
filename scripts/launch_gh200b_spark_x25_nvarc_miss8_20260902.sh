#!/usr/bin/env bash
set -Eeuo pipefail

umask 027

bundle=${SPARK_GATE_BUNDLE:-/home/ubuntu/arc2026-staged/spark-x25-nvarc-miss8-20260902}
root=${SPARK_GATE_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/spark_x25_nvarc93k_top2_miss8_c8_gh200b_20260902}
base=/home/ubuntu/arc2026-staged/qwen38-opencode-shortest120-timing-20260901
occ=/home/ubuntu/arc2026-staged/qwen38-opencode-arc15-occurrence2-confirm8-20260901
smoke=/lambda/nfs/east-3/arc2026-drm/runs/spark_x25_4b_opencode_tool_smoke_retry3_20260902
model=/lambda/nfs/east-3/arc2026-drm/models/XHToken--Spark-X2.5-4B--1e4c2477f330d1f11304d0dc092a9dbf4075f470
plan=${SPARK_GATE_PLAN:-$bundle/docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_run_plan_20260902.json}
panel=$bundle/docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_panel_20260902.json
challenges=$occ/data/arc-agi-1-5_eval_set_100_hard_challenges.json
baseline=$occ/prepared/empty_baseline.json
runner=$base/scripts/run_nvarc_opencode_fallback.py
service=${SPARK_GATE_SERVICE:-arc-gh200b-spark-x25-nvarc-miss8-20260902.service}
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
spark_container=${SPARK_GATE_CONTAINER:-spark-x25-nvarc-miss8-20260902}
spark_image=arc/spark-x25-vllm:0.28.0-plugin-3e1040e
spark_image_id=sha256:04a8bc04f26c3d87b6f4ddc2357c4fd5e90e4b6e96e8752ccde4ef61a7706099
expected_plan_sha=${SPARK_GATE_EXPECTED_PLAN_SHA:-fb2e112105a67af60266b5cfb865ac218c335ebd3050e99b8052f5f77207db1e}

chat_template_args=()
if [[ "${SPARK_GATE_DISABLE_THINKING:-0}" == 1 ]]; then
  chat_template_args=(--default-chat-template-kwargs '{"enable_thinking":false}')
fi

production_stopped=0
spark_id=

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
sha() { sha256sum -- "$1" | awk '{print $1}'; }
atomic_marker() {
  local target=$1
  shift
  printf '%s\n' "$@" >"$target.pending.$$"
  mv -- "$target.pending.$$" "$target"
}
seal() {
  (
    cd "$root"
    local pending="SHA256SUMS.pending.$$"
    # The pending basename is explicitly excluded from the input set.
    # shellcheck disable=SC2094
    find . -type f ! -name SHA256SUMS ! -name "$pending" -print0 |
      sort -z | xargs -0 -r sha256sum >"$pending"
    mv -- "$pending" SHA256SUMS
    sha256sum -c SHA256SUMS >/dev/null
  )
}
container_id() { sudo docker inspect --format '{{.Id}}' "$1" 2>/dev/null || true; }
container_running() { [[ "$(sudo docker inspect --format '{{.State.Running}}' "$1" 2>/dev/null || true)" == true ]]; }
zero_requests() {
  local port=$1 metrics running waiting
  metrics=$(curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics") || return 1
  running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running([{ ]|$)/{s+=$NF} END{print s+0}')
  waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting([{ ]|$)/{s+=$NF} END{print s+0}')
  [[ "$running" == 0 && "$waiting" == 0 ]]
}
production_ready() {
  container_running "$production" &&
    [[ "$(container_id "$production")" == "$production_id" ]] &&
    curl -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null &&
    [[ "$(curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(",".join(sorted(x["id"] for x in json.load(sys.stdin)["data"])))')" == qwen38-nvfp4 ]] &&
    zero_requests 8000
}
restore_production() {
  local deadline
  (( production_stopped )) || return 0
  say "restoring exact Qwen production"
  [[ "$(container_id "$production")" == "$production_id" ]] || return 1
  sudo docker start "$production" >/dev/null
  deadline=$((SECONDS + 900))
  while (( SECONDS < deadline )); do
    if production_ready; then
      production_stopped=0
      atomic_marker "$root/SERVER_RESTORED" \
        "utc=$(date -u +%FT%TZ)" "container=$production" "container_id=$production_id" \
        "requests_running=0" "requests_waiting=0"
      return 0
    fi
    sleep 5
  done
  return 1
}
cleanup() {
  local rc=$? current
  trap - EXIT INT TERM HUP
  set +e
  if [[ -n "$spark_id" ]]; then
    current=$(container_id "$spark_container")
    if [[ "$current" == "$spark_id" ]]; then
      sudo docker stop --time 120 "$spark_container" >/dev/null 2>&1 || true
      sudo docker rm "$spark_container" >/dev/null 2>&1 || true
    elif [[ -n "$current" ]]; then
      rc=96
    fi
  fi
  if (( production_stopped )); then
    restore_production || rc=97
  fi
  if [[ -d "$root" ]]; then
    nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/GPU_AFTER.csv" 2>/dev/null || true
    if [[ $rc -ne 0 ]]; then
      atomic_marker "$root/FAILED" "utc=$(date -u +%FT%TZ)" "rc=$rc"
    fi
    seal || rc=98
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -d "$bundle" && -f "$bundle/STAGE_SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
[[ "$(sha "$plan")" == "$expected_plan_sha" ]]
[[ "$(sha "$panel")" == 75f766bab1d340583cd1801620b1b780b89463b6fa5b558ff3a9eba5f98bec91 ]]
[[ "$(sha "$model/SNAPSHOT_COMPLETE.json")" == 8bfe5fb14af5a8872b06e9ccedcd7439d9c7c94ad58236800c3200bb6bd1632c ]]
[[ "$(sha "$smoke/SHA256SUMS")" == ce77072bbc5f5dc3b496f3d54a2e36c94abde6214dcb7a16c7c9a49752a62c50 ]]
(cd "$smoke" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$smoke/SPARK_TOOL_SMOKE_COMPLETE" && -f "$smoke/AUDIT_COMPLETE" && -f "$smoke/SERVER_RESTORED" ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$spark_image")" == "$spark_image_id" ]]
(cd "$base" && sha256sum -c --quiet SHA256SUMS)
(cd "$occ" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha "$challenges")" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha "$baseline")" == c569faf8fd497f2f770b71578dbc7a8f440c7048885fce2c99ee1e77165389d0 ]]
[[ "$(sha "$runner")" == 05c087c7f20c6fbbeb0f8b12524f3ee6a5635a28d2735dfb285d4cf83deca733 ]]
[[ "$(sha /home/ubuntu/.opencode/bin/opencode)" == ef8514274321679d97f1c7f2ad251890d7f073f2fca743859f379bff55085ac8 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service" ]]
production_ready
sleep 2
production_ready
[[ -z "$(sudo docker ps -q --filter name=^/${spark_container}$)" ]]
if ss -H -ltn 'sport = :18000' | grep -q .; then
  exit 1
fi

mkdir -p "$root"
cp -- "$plan" "$root/plan.json"
cp -- "$panel" "$root/panel.json"
cp -- "$bundle/STAGE_SHA256SUMS" "$root/"
sudo docker inspect "$production" | tee "$root/production_container.before.inspect.json" >/dev/null
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/GPU_BEFORE.csv"
atomic_marker "$root/STARTED" \
  "utc=$(date -u +%FT%TZ)" "model=spark25" "tasks=8" "queries=8" \
  "solutions_sent_to_model=false" "nvarc_predictions_sent_to_model=false"

say "stopping exact zero-request Qwen production"
sudo docker stop --time 180 "$production" >/dev/null
production_stopped=1
[[ "$(container_id "$production")" == "$production_id" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]

say "starting exact Spark server"
spark_id=$(sudo docker run -d \
  --name "$spark_container" --gpus device=0 --ipc=host --shm-size=8g --network host \
  -v "$model:/models/Spark-X2.5-4B:ro" "$spark_image" \
  --model /models/Spark-X2.5-4B --host 127.0.0.1 --port 18000 --dtype bfloat16 \
  --trust-remote-code --served-model-name spark25 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.70 --max-model-len 65536 --max-num-seqs 8 \
  --max-num-batched-tokens 16384 --enable-auto-tool-choice --tool-call-parser spark25 \
  --chat-template /models/Spark-X2.5-4B/chat_template.jinja "${chat_template_args[@]}")
[[ "$(container_id "$spark_container")" == "$spark_id" ]]
deadline=$((SECONDS + 900))
while (( SECONDS < deadline )); do
  if curl -fsS --max-time 5 http://127.0.0.1:18000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models | python3 -c 'import json,sys; print(",".join(sorted(x["id"] for x in json.load(sys.stdin)["data"])))')" == spark25 ]]; then
    break
  fi
  sleep 5
done
curl -fsS --max-time 5 http://127.0.0.1:18000/health >/dev/null
zero_requests 18000
sudo docker inspect "$spark_container" | tee "$root/spark_container.inspect.json" >/dev/null
sudo docker logs "$spark_container" 2>&1 | tee "$root/spark_server.ready.log" >/dev/null || true
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/GPU_SPARK_READY.csv"

say "running frozen NVARC-miss8 Spark OpenCode gate"
started=$(date +%s.%N)
set +e
timeout --signal=TERM --kill-after=60 3000 env PYTHONPATH="$base" python3 -u "$runner" \
  --challenges "$challenges" --nvarc-submission "$baseline" \
  --output "$root/submission.json" --records-output "$root/records.json" --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:18000 --model-id spark25 \
  --opencode-variant xhigh --progressive-repair-opencode-variant xhigh \
  --context-size 65536 --output-limit 32768 --stage-timeout 1200 \
  --max-unmodified-solver-steps 6 --detailed-training-feedback \
  --no-write-rescue-timeout 600 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
  --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 --precommit-output-limit 1 \
  --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 --airv-mode single \
  --structured-synthesis-prompt --single-code-only --code-only-phase2-prompt \
  --job-order visible-sjf --concurrency 8 --deadline-seconds 2880 --final-buffer-seconds 60 \
  --allowed-task-ids task_57,task_61,task_62,task_77,task_80,task_82,task_96,task_100 \
  --prompt-only-test-inputs --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
  >"$root/run.log" 2>&1
rc=$?
set -e
ended=$(date +%s.%N)
printf '%s\n' "$rc" >"$root/RUNNER_EXIT_CODE"
python3 - "$root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(json.dumps({
    "started_unix": float(sys.argv[2]),
    "ended_unix": float(sys.argv[3]),
    "wall_seconds": float(sys.argv[3]) - float(sys.argv[2]),
}, indent=2, sort_keys=True) + "\n")
PY
[[ "$rc" == 0 ]]
[[ -s "$root/records.json" && -s "$root/submission.json" ]]
cp --reflink=auto "$root/records.json" "$root/final.records.json"
atomic_marker "$root/REMOTE_GENERATION_COMPLETE" \
  "utc=$(date -u +%FT%TZ)" "status=complete" "tasks=8" \
  "solutions_sent_to_model=false" "nvarc_predictions_sent_to_model=false"
say "generation complete; cleanup will restore Qwen"
