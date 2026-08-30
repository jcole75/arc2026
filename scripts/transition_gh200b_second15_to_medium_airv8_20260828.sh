#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/arc2026

current_pid=249655
current_starttime=516420148
current_match=qwen38_27b_nvfp4_opencode_medium_pre32k_c8_holdout15b_hostB_20260828
current_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_medium_pre32k_c8_holdout15b_hostB_20260828
current_state="$current_root/orchestrator.state.json"
current_plan=eval_out/gh200b_medium_pre32k_c8_holdout15b_plan_20260828.json
current_plan_file_sha=e5d74e7dad910cdba72894c7b612d3cac9e138846cb254413b064dac9ab88498
current_plan_canonical_sha=49739862715eb7c94907e4818cb1a65e77a59a20b00abd3bee2985034debe2b3
evaluator=scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py
evaluator_sha=a17adaed57f4266a5383ff8e9d993561b1ba9a75afa4ec0ce595b2b58bd0336e
next_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
task_ids=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

pid_identity() {
  [[ -r "/proc/$current_pid/stat" ]] || return 1
  [[ "$(awk '{print $22}' "/proc/$current_pid/stat")" == "$current_starttime" ]]
}

pid_is_current_run() {
  pid_identity || return 1
  [[ -r "/proc/$current_pid/cmdline" ]] || return 1
  tr '\0' ' ' <"/proc/$current_pid/cmdline" | grep -F -- "$current_match" >/dev/null
}

[[ "$(sha256sum "$current_plan" | awk '{print $1}')" == "$current_plan_file_sha" ]]
[[ ! -e "$next_root" ]]

echo "[$(date -Is)] waiting for exact B second15 pid=$current_pid starttime=$current_starttime"
while pid_is_current_run; do
  sleep 10
done
if [[ -e "/proc/$current_pid" ]]; then
  echo "[$(date -Is)] B second15 PID identity changed; refusing AIRV8 transition" >&2
  exit 1
fi

python3 - "$current_state" "$current_plan_canonical_sha" <<'PY'
import json, sys
state_path, expected_plan_sha = sys.argv[1:]
state = json.load(open(state_path))
if state.get("plan_sha256") != expected_plan_sha:
    raise SystemExit("B second15 canonical plan hash mismatch")
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
if len(statuses) != 15 or any(value != "complete" for value in statuses):
    raise SystemExit(f"B second15 is not naturally complete: {statuses}")
print("B second15 naturally complete: 15/15")
PY

[[ "$(sha256sum "$evaluator" | awk '{print $1}')" == "$evaluator_sha" ]]
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

mkdir -p "$next_root"
chown ubuntu:ubuntu "$next_root"
exec /usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u "$evaluator" \
  --base-url http://127.0.0.1:8000 \
  --model-name qwen38-nvfp4 \
  --task-ids "$task_ids" \
  --output "$next_root/result.json" \
  --outer-views identity,rot90,rot180,rot270,hmirror,vmirror,dmirror,cmirror \
  --parallel-workers 8 \
  --scratch-root "$next_root/scratch" \
  --root-path /home/ubuntu/arc2026 \
  --bwrap-bin /usr/bin/bwrap \
  --max-tokens 12288 \
  --timeout-s 1800 \
  --wait-s 60 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 0.0 \
  --repetition-penalty 1.0 \
  --reasoning-effort medium \
  --reasoning-budget -1 \
  --thinking-token-budget 8192 \
  --reasoning-control legacy \
  --chat-template-thinking on \
  --tool-profile nemotron_sft \
  --max-tool-rounds 2 \
  --forced-verification-retries 1 \
  --consensus-min-votes 6 \
  --defer-solutions-until-scoring
