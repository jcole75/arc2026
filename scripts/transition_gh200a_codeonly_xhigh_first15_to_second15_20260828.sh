#!/usr/bin/env bash
set -euo pipefail

current_pid=3172276
current_starttime=520273941
current_match=qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15_hostA_20260828
current_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15_hostA_20260828
plan=eval_out/gh200a_codeonly_xhigh_pre32k_c8_holdout15b_plan_20260828.json
expected_plan_sha=f448859abee010ece7c6134b28c1b3a6336881b5c9b7b5faea923c4c7ba7eba6
output_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15b_hostA_20260828
state="$output_root/orchestrator.state.json"
pid_file="$output_root/orchestrator.pid"

pid_matches() {
  local pid=$1 expected_start=$2 expected_text=$3
  [[ -r "/proc/$pid/stat" && -r "/proc/$pid/cmdline" ]] || return 1
  [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$expected_start" ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" | grep -F -- "$expected_text" >/dev/null
}

if ! pid_matches "$current_pid" "$current_starttime" "$current_match"; then
  echo "[$(date -Is)] exact first15 evaluator identity is absent before wait" >&2
  exit 1
fi
if [[ "$(sha256sum "$plan" | awk '{print $1}')" != "$expected_plan_sha" ]]; then
  echo "[$(date -Is)] second15 plan hash mismatch" >&2
  exit 1
fi
if [[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" != 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]; then
  echo "[$(date -Is)] empty NVARC hash mismatch" >&2
  exit 1
fi
if [[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" != 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]; then
  echo "[$(date -Is)] fallback runner hash mismatch" >&2
  exit 1
fi

echo "[$(date -Is)] waiting for exact code-only xhigh first15 pid=$current_pid starttime=$current_starttime"
while pid_matches "$current_pid" "$current_starttime" "$current_match"; do
  sleep 10
done
if [[ -e "/proc/$current_pid" ]]; then
  echo "[$(date -Is)] first15 PID identity changed; refusing transition" >&2
  exit 1
fi

python3 - "$current_root/orchestrator.state.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
complete = sum(value == "complete" for value in statuses)
if len(statuses) != 15 or complete != 15:
    raise SystemExit(f"first15 was not naturally complete: jobs={len(statuses)} complete={complete}")
print("first15 naturally complete: 15/15; launching complementary second15")
PY

curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

exec /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$state" \
  --pid-file "$pid_file" \
  --poll-seconds 2
