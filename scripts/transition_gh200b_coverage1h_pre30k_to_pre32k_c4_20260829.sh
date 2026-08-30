#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
upstream_pid=2532347
upstream_starttime=522840143
upstream_state=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre30k_xhigh_c8_holdout15_gh200b_20260828/orchestrator.state.json
upstream_plan_sha=4e37ae5c324bdda188f990eca4cb2f937fc0aae29207ffd11778941a1f96b1a0
plan=$repo/eval_out/gh200b_coverage1h_pre32k_xhigh_c4_holdout15_plan_20260829.json
plan_file_sha=a7494de07f0333d8ad26aa9473ebe42d6f5cd13fbe36b8a3806903356f04d570
plan_canonical_sha=676aae8486fb2dce6178cc40d4af1e0e4e43421ef14d776b010ee9ed68baaa72
settings_sha=2d655a84a9089f642e44c9f3c9f7bb0894711a37728efb2c99994ba06fc6ea55
output_root=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c4_holdout15_gh200b_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$plan_file_sha" ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78 ]]
[[ "$(sha256sum scripts/eval_opencode_precommit_reconcile_arc2.py | awk '{print $1}')" == 0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c ]]
[[ "$(sha256sum src/modules/opencode_arc_runner.py | awk '{print $1}')" == 7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e ]]
[[ ! -e "$output_root" ]]

PYTHONPATH=scripts python3 - "$plan" "$plan_canonical_sha" "$settings_sha" <<'PY'
import sys
from pathlib import Path
from orchestrate_opencode_experiment_queue import _canonical_sha, build_jobs, load_plan

plan = load_plan(Path(sys.argv[1]))
jobs = build_jobs(plan, Path("/tmp/coverage1h_pre32k_c4_preflight"))
argv = plan["experiments"][0]["argv"]
if _canonical_sha(plan) != sys.argv[2] or plan.get("target_concurrency") != 4:
    raise SystemExit("B c4/pre32K plan hash or concurrency mismatch")
if len(jobs) != 15 or sum(job["expected_query_count"] for job in jobs) != 25:
    raise SystemExit("B c4/pre32K manifest mismatch")
if {job["settings_sha256"] for job in jobs} != {sys.argv[3]}:
    raise SystemExit("B c4/pre32K settings hash mismatch")
expected = (
    ("--context-size", "65536"),
    ("--output-limit", "32768"),
    ("--stage-timeout", "3600"),
    ("--precommit-timeout", "3600"),
    ("--precommit-output-limit", "32768"),
)
for option, value in expected:
    index = argv.index(option)
    if argv[index + 1] != value:
        raise SystemExit(f"B c4/pre32K option mismatch: {option}")
for required in ("--prompt-only-test-inputs", "--stop-on-training-pass", "--opencode-sandbox"):
    if required not in argv:
        raise SystemExit(f"B c4/pre32K safety setting missing: {required}")
if argv[argv.index("--sandbox-network-mode") + 1] != "isolated":
    raise SystemExit("B c4/pre32K sandbox is not network-isolated")
PY

if [[ -r "/proc/$upstream_pid/stat" ]]; then
  [[ "$(awk '{print $22}' "/proc/$upstream_pid/stat")" == "$upstream_starttime" ]]
fi
say "waiting for B coverage1h c8/pre30K pid=$upstream_pid"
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
    raise SystemExit("B upstream plan hash mismatch")
if len(statuses) != 15 or any(value != "complete" for value in statuses):
    raise SystemExit("B upstream did not complete all 15 tasks naturally")
print("B c8/pre30K naturally complete: 15/15")
PY

if pgrep -af 'orchestrate_opencode_experiment_queue.py' | grep -v "$output_root" | grep -q .; then
  say "another OpenCode orchestrator is active; refusing duplicate launch" >&2
  exit 1
fi
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/sbin/runuser -u ubuntu -- /usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

say "launching matched c4/pre32K holdout15 arm for Kaggle per-replica concurrency evidence"
exec /usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u \
  scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$plan" \
  --output-root "$output_root" \
  --state "$output_root/orchestrator.state.json" \
  --pid-file "$output_root/orchestrator.pid" \
  --poll-seconds 2
