#!/usr/bin/env bash
set -euo pipefail

flash_orchestrator_pid=1982363
flash_orchestrator_starttime=517375661
flash_orchestrator_match=qwen38_flash_next_q2_confirm15_pdloff_c4_plan_20260827.json
flash_server_pid=1981514
flash_server_starttime=517372875
flash_server_match='--alias qwen38-flash-next-q2'
flash_root=/home/ubuntu/arc2026/eval_out/qwen38_flash_next_q2_confirm15_pdloff_c4_20260827
container=qwen38-opencode-precommit-fixed-c30
plan=eval_out/gh200a_codeonly_xhigh_pre32k_c8_holdout15_plan_20260828.json
output_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15_hostA_20260828
state="$output_root/orchestrator.state.json"
pid_file="$output_root/orchestrator.pid"

pid_matches() {
  local pid=$1 expected_start=$2 expected_text=$3
  [[ -r "/proc/$pid/stat" && -r "/proc/$pid/cmdline" ]] || return 1
  [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$expected_start" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" | grep -F -- "$expected_text" >/dev/null
}

if ! pid_matches "$flash_orchestrator_pid" "$flash_orchestrator_starttime" "$flash_orchestrator_match"; then
  echo "[$(date -Is)] exact Flash orchestrator identity is absent before wait" >&2
  exit 1
fi

echo "[$(date -Is)] waiting for exact Flash orchestrator pid=$flash_orchestrator_pid starttime=$flash_orchestrator_starttime"
while pid_matches "$flash_orchestrator_pid" "$flash_orchestrator_starttime" "$flash_orchestrator_match"; do
  sleep 10
done
if [[ -e "/proc/$flash_orchestrator_pid" ]]; then
  echo "[$(date -Is)] Flash orchestrator PID identity changed; refusing transition" >&2
  exit 1
fi

python3 - "$flash_root/orchestrator.state.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
terminal = sum(value in {"complete", "failed"} for value in statuses)
active = sum(value == "running" for value in statuses)
pending = sum(value == "pending" for value in statuses)
if len(statuses) != 15 or terminal != 15 or active or pending:
    raise SystemExit(
        f"Flash state is not terminal: jobs={len(statuses)} terminal={terminal} "
        f"active={active} pending={pending}"
    )
print(f"Flash terminal verified: {terminal}/15 jobs")
PY

if ! pid_matches "$flash_server_pid" "$flash_server_starttime" "$flash_server_match"; then
  echo "[$(date -Is)] exact Flash server identity missing; refusing broad stop" >&2
  exit 1
fi
kill -TERM "$flash_server_pid"
for _ in $(seq 1 90); do
  if ! kill -0 "$flash_server_pid" 2>/dev/null; then
    break
  fi
  sleep 2
done
if kill -0 "$flash_server_pid" 2>/dev/null; then
  echo "[$(date -Is)] Flash server did not stop cleanly" >&2
  exit 1
fi
if pgrep -af llama-server | grep -F -- '--alias qwen38-flash-next-q2' >/dev/null; then
  echo "[$(date -Is)] another Flash server remains; refusing vLLM start" >&2
  exit 1
fi

container_cmd=$(sudo -n docker inspect "$container" --format '{{json .Config.Cmd}}')
container_running=$(sudo -n docker inspect "$container" --format '{{.State.Running}}')
if [[ "$container_running" != false ]] ||
   [[ "$container_cmd" != *'/models/Qwen3.8-27B-NVFP4'* ]] ||
   [[ "$container_cmd" != *'--port","8000'* ]]; then
  echo "[$(date -Is)] preserved container identity/config mismatch" >&2
  exit 1
fi
sudo -n docker start "$container" >/dev/null

for _ in $(seq 1 240); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    if [[ "$model_id" == qwen38-nvfp4 ]]; then
      echo "[$(date -Is)] restored preserved 27B vLLM container; launching code-only xhigh speed arm"
      exec /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
        --plan "$plan" \
        --output-root "$output_root" \
        --state "$state" \
        --pid-file "$pid_file" \
        --poll-seconds 2
    fi
  fi
  sleep 5
done

echo "[$(date -Is)] preserved vLLM container did not become healthy" >&2
exit 1
