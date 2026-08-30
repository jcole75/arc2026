#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/arc2026
upstream_pid=325897
upstream_starttime=523580398
upstream_state=$repo/eval_out/qwen38_27b_nvfp4_xhigh_pre32k_c8_visible_lpt_replicate3_holdout15_gh200a_20260828/orchestrator.state.json
plan=$repo/eval_out/gh200a_codeonly_xhigh_ctx16k_coverage1h_c8_holdout15_plan_20260828.json
expected_plan_sha=6791ef8dd46087704ef313713e60cf9469b3a1bbb9bb3ee2e86e1d5a2a0be1ea
output_root=$repo/eval_out/qwen38_27b_nvfp4_codeonly_xhigh_ctx16k_coverage1h_c8_holdout15_gh200a_20260828

cd "$repo"
[[ -r "/proc/$upstream_pid/stat" ]]
[[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ ! -e "$output_root" ]]

echo "[$(date -Is)] waiting for A replicate3 pid=$upstream_pid starttime=$upstream_starttime"
while [[ -r "/proc/$upstream_pid/stat" ]] &&
      [[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]; do
  sleep 10
done
if [[ -e "/proc/$upstream_pid" ]]; then
  echo "[$(date -Is)] upstream PID identity changed; refusing transition" >&2
  exit 1
fi

python3 - "$upstream_state" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
complete = sum(value == "complete" for value in statuses)
if len(statuses) != 15 or complete != 15:
    raise SystemExit(f"A replicate3 was not naturally complete: jobs={len(statuses)} complete={complete}")
print("A replicate3 naturally complete: 15/15")
PY

curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

# Prove the effective ubuntu identity can traverse the source tree and create
# the isolated bubblewrap namespace before launching any scored task.
/usr/sbin/runuser -u ubuntu -- test -r "$plan"
/usr/sbin/runuser -u ubuntu -- /usr/bin/bwrap \
  --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

exec /usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u \
  scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$output_root/orchestrator.state.json" \
  --pid-file "$output_root/orchestrator.pid" \
  --poll-seconds 2
