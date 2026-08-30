#!/usr/bin/env bash
set -euo pipefail

upstream_pid=3172276
upstream_starttime=520273941
upstream_state=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_xhigh_pre32k_c8_holdout15_hostA_20260828/orchestrator.state.json
plan=eval_out/gh200a_codeonly_medium_ctx16k_c8_holdout15_plan_20260828.json
expected_plan_sha=af4cfbd1271f89c71b210d49b5afca7bdc80dfac038ab5b15293d3d559093f53
output_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_opencode_codeonly_medium_ctx16k_c8_holdout15_hostA_20260828

[[ -r "/proc/$upstream_pid/stat" ]]
[[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ ! -e "$output_root" ]]

echo "[$(date -Is)] waiting for A first15 pid=$upstream_pid starttime=$upstream_starttime"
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
    raise SystemExit(f"A first15 was not naturally complete: jobs={len(statuses)} complete={complete}")
print("A first15 naturally complete: 15/15")
PY

curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

orchestrator=(/usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$output_root/orchestrator.state.json" \
  --pid-file "$output_root/orchestrator.pid" \
  --poll-seconds 2)

# These guards may be installed as root-owned system services.  OpenCode's
# bubblewrap sandbox must inherit the ubuntu identity so that its user
# namespace can traverse /home/ubuntu (mode 0750).  A root-run orchestrator
# creates apparently readable scratch trees but bwrap then rejects the source
# path with EACCES after UID mapping.
if [[ "$(id -u)" -eq 0 ]]; then
  exec /usr/sbin/runuser -u ubuntu -- "${orchestrator[@]}"
fi
exec "${orchestrator[@]}"
