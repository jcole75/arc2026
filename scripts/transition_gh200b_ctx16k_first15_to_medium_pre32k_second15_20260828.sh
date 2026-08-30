#!/usr/bin/env bash
set -euo pipefail

current_pid=96547
current_starttime=515967802
current_match=qwen38_27b_nvfp4_opencode_codeonly_xhigh_ctx16k_c8_holdout15_hostB_20260828
current_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_ctx16k_c8_holdout15_hostB_20260828
current_pid_file="$current_root/orchestrator.pid"
current_state="$current_root/orchestrator.state.json"
stop_receipt="$current_root/registered_stop_gate.json"
current_plan=eval_out/gh200b_codeonly_xhigh_ctx16k_c8_holdout15_plan_20260828.json
current_plan_file_sha=eed5ce563246d5d9f3d8ecd6131edeaaa0de8e5314a7ca24257ca7a2fd6b9fea
current_plan_canonical_sha=b7ade8ab60e2c782d3b316fefbc9128b2dbad9f5d86ea35c6c0c78389da7b6cc
next_plan=eval_out/gh200b_medium_pre32k_c8_holdout15b_plan_20260828.json
next_plan_file_sha=e5d74e7dad910cdba72894c7b612d3cac9e138846cb254413b064dac9ab88498
output_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_medium_pre32k_c8_holdout15b_hostB_20260828

pid_identity() {
  [[ -r "/proc/$current_pid/stat" ]] || return 1
  [[ "$(awk '{print $22}' "/proc/$current_pid/stat")" == "$current_starttime" ]]
}

pid_is_ctx16k() {
  pid_identity || return 1
  [[ -r "/proc/$current_pid/cmdline" ]] || return 1
  tr '\0' ' ' <"/proc/$current_pid/cmdline" | grep -F -- "$current_match" >/dev/null
}

[[ "$(sha256sum "$current_plan" | awk '{print $1}')" == "$current_plan_file_sha" ]]
[[ "$(sha256sum "$next_plan" | awk '{print $1}')" == "$next_plan_file_sha" ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ ! -e "$output_root" ]]
pid_identity

echo "[$(date -Is)] waiting to capture exact B ctx16K evaluator pid=$current_pid starttime=$current_starttime"
while pid_identity; do
  if [[ -s "$current_pid_file" ]] &&
     [[ "$(cat "$current_pid_file")" == "$current_pid" ]] &&
     pid_is_ctx16k; then
    break
  fi
  sleep 10
done
if ! pid_is_ctx16k; then
  echo "[$(date -Is)] B ctx16K evaluator never launched under the exact PID identity" >&2
  exit 1
fi
echo "[$(date -Is)] captured exact B ctx16K evaluator"

while pid_is_ctx16k; do
  sleep 10
done
if [[ -e "/proc/$current_pid" ]]; then
  echo "[$(date -Is)] B ctx16K PID identity changed; refusing transition" >&2
  exit 1
fi

python3 - "$current_state" "$stop_receipt" "$current_plan_canonical_sha" <<'PY'
import json, os, sys
state_path, receipt_path, expected_plan_sha = sys.argv[1:]
state = json.load(open(state_path))
if state.get("plan_sha256") != expected_plan_sha:
    raise SystemExit("B ctx16K canonical plan hash mismatch")
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
complete = sum(value == "complete" for value in statuses)
if len(statuses) == 15 and complete == 15:
    print("B ctx16K naturally complete: 15/15")
else:
    receipt = json.load(open(receipt_path)) if os.path.isfile(receipt_path) else {}
    valid = (
        receipt.get("reason") == "registered_matched_reference_stop_gate"
        and receipt.get("plan_canonical_sha256") == expected_plan_sha
        and int(receipt.get("matched_tasks", 0)) >= 8
        and float(receipt.get("reference_top1_points", 0)) >= 2
        and float(receipt.get("historical_ease_ratio", 0)) >= 0.8
        and float(receipt.get("top1_ratio", 1)) < 0.5
        and float(receipt.get("top2_ratio", 1)) < 0.5
    )
    if not valid:
        raise SystemExit(f"B ctx16K did not complete and has no valid stop receipt: jobs={len(statuses)} complete={complete}")
    print(f"B ctx16K registered stop accepted: jobs={len(statuses)} complete={complete}")
PY

curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

exec /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$next_plan" \
  --output-root "$output_root" \
  --state "$output_root/orchestrator.state.json" \
  --pid-file "$output_root/orchestrator.pid" \
  --poll-seconds 2
