#!/usr/bin/env bash
set -euo pipefail

current_pid=3579635
current_starttime=520872484
current_match=qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828
current_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828
current_pid_file="$current_root/orchestrator.pid"
current_state="$current_root/orchestrator.state.json"
stop_receipt="$current_root/registered_stop_gate.json"
current_plan=eval_out/gh200a_codeonly_medium_ctx16k_c8_holdout15_plan_20260828.json
current_plan_file_sha=af4cfbd1271f89c71b210d49b5afca7bdc80dfac038ab5b15293d3d559093f53
current_plan_canonical_sha=91ca86988625222bdd9758c5f09d56708bf5cbbba4b6a35792a2dda470b215cf
next_plan=eval_out/gh200a_codeonly_xhigh_pre32k_c8_holdout15b_plan_20260828.json
next_plan_file_sha=f448859abee010ece7c6134b28c1b3a6336881b5c9b7b5faea923c4c7ba7eba6
output_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15b_hostA_20260828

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

echo "[$(date -Is)] waiting to capture exact A ctx16K evaluator pid=$current_pid starttime=$current_starttime"
while pid_identity; do
  if [[ -s "$current_pid_file" ]] &&
     [[ "$(cat "$current_pid_file")" == "$current_pid" ]] &&
     pid_is_ctx16k; then
    break
  fi
  sleep 10
done
if ! pid_is_ctx16k; then
  echo "[$(date -Is)] A ctx16K evaluator never launched under the exact PID identity" >&2
  exit 1
fi
echo "[$(date -Is)] captured exact A ctx16K evaluator"

while pid_is_ctx16k; do
  sleep 10
done
if [[ -e "/proc/$current_pid" ]]; then
  echo "[$(date -Is)] A ctx16K PID identity changed; refusing transition" >&2
  exit 1
fi

python3 - "$current_state" "$stop_receipt" "$current_plan_canonical_sha" <<'PY'
import json, os, sys
state_path, receipt_path, expected_plan_sha = sys.argv[1:]
state = json.load(open(state_path))
if state.get("plan_sha256") != expected_plan_sha:
    raise SystemExit("A ctx16K canonical plan hash mismatch")
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
complete = sum(value == "complete" for value in statuses)
if len(statuses) == 15 and complete == 15:
    print("A ctx16K naturally complete: 15/15")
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
        raise SystemExit(f"A ctx16K did not complete and has no valid stop receipt: jobs={len(statuses)} complete={complete}")
    print(f"A ctx16K registered stop accepted: jobs={len(statuses)} complete={complete}")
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
