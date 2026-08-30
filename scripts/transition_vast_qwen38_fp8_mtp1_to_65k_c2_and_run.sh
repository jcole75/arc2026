#!/usr/bin/env bash
set -euo pipefail

vast_host=ssh2.vast.ai
vast_port=12812
vast_key=/home/jcole75/.ssh/vast_ai_ed25519
vast_control=/tmp/arc-vast-48962813.sock
current_eval=eval_qwen38_27b_arc2_holdout30_nested_airv.py
current_root=quality_medium_identity_holdout15_32k_c4
remote_launch=/workspace/arc-stage1/launch_vast_qwen38_fp8_tp2_mtp1_arc_65k_c2.sh
remote_log=/workspace/arc-stage1/server_mtp1_arc_65k_c2.log
remote_pid=/workspace/arc-stage1/server_mtp1_arc_65k_c2.pid

if pgrep -af "$current_eval" | grep -F "$current_root" >/dev/null; then
  echo "[$(date -Is)] refusing server transition while the 32K c4 evaluator is still active" >&2
  exit 1
fi

ssh_args=(
  -o BatchMode=yes
  -o ControlPath="$vast_control"
  -i "$vast_key"
  -p "$vast_port"
  "root@$vast_host"
)

ssh "${ssh_args[@]}" bash -s -- "$remote_launch" "$remote_log" "$remote_pid" <<'REMOTE'
set -euo pipefail
remote_launch=$1
remote_log=$2
remote_pid=$3

mapfile -t server_pids < <(
  ps -eo pid=,args= | awk '
    /\/usr\/local\/bin\/vllm serve Qwen\/Qwen3\.8-27B-FP8/ &&
    /--max-model-len 32768/ && /--max-num-seqs 4/ {print $1}'
)
if [[ ${#server_pids[@]} -ne 1 ]]; then
  echo "expected exactly one 32K/c4 FP8 server, found ${#server_pids[@]}" >&2
  exit 1
fi

old_pid=${server_pids[0]}
kill -TERM "$old_pid"
for _ in $(seq 1 90); do
  if ! kill -0 "$old_pid" 2>/dev/null; then
    break
  fi
  sleep 2
done
if kill -0 "$old_pid" 2>/dev/null; then
  echo "32K/c4 FP8 server did not stop cleanly" >&2
  exit 1
fi
if ps -eo args= | grep -q '[v]llm serve Qwen/Qwen3.8-27B-FP8'; then
  echo "another FP8 server remains after the scoped stop" >&2
  exit 1
fi

nohup "$remote_launch" >"$remote_log" 2>&1 </dev/null &
new_pid=$!
printf '%s\n' "$new_pid" >"$remote_pid"
echo "[$(date -Is)] launched 65K/c2 FP8 MTP1 server pid=$new_pid"
REMOTE

for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:18000/health >/dev/null 2>&1; then
    model_len=$(curl -fsS --max-time 5 http://127.0.0.1:18000/v1/models | \
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0].get("max_model_len"))')
    if [[ "$model_len" == "65536" ]]; then
      echo "[$(date -Is)] verified 65K/c2 server health and max_model_len=$model_len"
      exec /home/jcole75/arc2026/scripts/run_vast_qwen38_fp8_mtp1_medium_holdout15_65k_c2.sh
    fi
  fi
  sleep 3
done

echo "65K/c2 FP8 server did not become healthy with the requested context" >&2
exit 1
