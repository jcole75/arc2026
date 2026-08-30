#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/arc2026
upstream_pid=1210423
upstream_starttime=527095551
upstream_state=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c8_holdout15_gh200a_20260828/orchestrator.state.json
upstream_plan_sha=96a6911e46a48f0e2795c87d38e083655d35139ce06b64b182860dcca8ba8096
plan=$repo/eval_out/gh200a_coverage1h_pre28k_xhigh_c8_holdout15_plan_20260828.json
plan_file_sha=d8fa52a895436133206392666f6ae95e7f0645f65dccabaf02f317cf4f32677e
plan_canonical_sha=41b19c33cdd834aa9fe59b3f5ff9de15ce9b25043b557c6445762d8c84c7a0fc
output_root=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre28k_xhigh_c8_holdout15_gh200a_20260828

cd "$repo"
if [[ -r "/proc/$upstream_pid/stat" ]]; then
  [[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]
fi
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$plan_file_sha" ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78 ]]
[[ "$(sha256sum scripts/eval_opencode_precommit_reconcile_arc2.py | awk '{print $1}')" == 0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c ]]
[[ "$(sha256sum src/modules/opencode_arc_runner.py | awk '{print $1}')" == 7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e ]]
[[ ! -e "$output_root" ]]

PYTHONPATH=scripts python3 - "$plan" "$plan_canonical_sha" <<'PY'
import sys
from pathlib import Path
from orchestrate_opencode_experiment_queue import _canonical_sha, build_jobs, load_plan

plan = load_plan(Path(sys.argv[1]))
jobs = build_jobs(plan, Path("/tmp/coverage1h_pre28k_preflight"))
argv = plan["experiments"][0]["argv"]
if _canonical_sha(plan) != sys.argv[2] or len(jobs) != 15:
    raise SystemExit("A coverage1h pre28K plan validation failed")
if sum(job["expected_query_count"] for job in jobs) != 25:
    raise SystemExit("A coverage1h pre28K query count mismatch")
for option, expected in (("--output-limit", "28672"), ("--stage-timeout", "3600"), ("--precommit-timeout", "3600"), ("--precommit-output-limit", "28672")):
    index = argv.index(option)
    if argv[index + 1] != expected:
        raise SystemExit(f"A coverage setting mismatch: {option}")
for required in ("--prompt-only-test-inputs", "--stop-on-training-pass", "--opencode-sandbox"):
    if required not in argv:
        raise SystemExit(f"A coverage safety setting missing: {required}")
if len({job["settings_sha256"] for job in jobs}) != 1:
    raise SystemExit("A coverage settings are not frozen across tasks")
PY

echo "[$(date -Is)] waiting for A coverage1h pre32K pid=$upstream_pid"
while [[ -r "/proc/$upstream_pid/stat" ]] &&
      [[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]; do
  sleep 10
done
if [[ -r "/proc/$upstream_pid/stat" ]]; then
  [[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" != "$upstream_starttime" ]]
fi

python3 - "$upstream_state" "$upstream_plan_sha" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
if state.get("plan_sha256") != sys.argv[2]:
    raise SystemExit("A upstream plan hash mismatch")
if len(statuses) != 15 or sum(value == "complete" for value in statuses) != 15:
    raise SystemExit("A upstream was not naturally complete")
print("A coverage1h pre32K naturally complete: 15/15")
PY

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/sbin/runuser -u ubuntu -- /usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

exec /usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u \
  scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$output_root/orchestrator.state.json" \
  --pid-file "$output_root/orchestrator.pid" \
  --poll-seconds 2
