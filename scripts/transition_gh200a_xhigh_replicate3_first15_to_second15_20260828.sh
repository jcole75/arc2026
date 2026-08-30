#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200a-qwen38-xhigh-visible-lpt-replicate3-20260828.service
predecessor_root=$repo/eval_out/qwen38_27b_nvfp4_xhigh_pre32k_c8_visible_lpt_replicate3_holdout15_gh200a_20260828
expected_predecessor_plan_sha=acbac4e4bcc99dc9f4dabea8e1a15cf983d3bf3a102cacdbcf9f720fd2b36308
run_root=$repo/eval_out/qwen38_27b_nvfp4_xhigh_pre32k_c8_visible_lpt_replicate3_second15_gh200a_20260828
experiment=xhigh_pre32k_visible_lpt_replicate3_second15
plan=$repo/eval_out/qwen38_27b_nvfp4_xhigh_pre32k_c8_visible_lpt_replicate3_second15_gh200a_plan_20260828.json
state=$run_root/orchestrator.state.json
log=$run_root/transition.log
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
empty_nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
orchestrator=$repo/scripts/orchestrate_opencode_experiment_queue.py
sandbox_auditor=$repo/scripts/audit_opencode_sandbox_run_20260828.py
rescorer=$repo/scripts/independent_rescore_opencode_records_20260828.py
runtime_tool=$repo/src/modules/arc_tools.py
opencode_bin=/home/ubuntu/.opencode/bin/opencode

second15=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c
expected_visible_lpt=16b78196,62593bfd,4c416de3,36a08778,4a21e3da,f560132c,abc82100,c7f57c3e,9385bd28,409aa875,7b3084d4,247ef758,16de56c4,3dc255db,d35bdbdc

mkdir -p "$run_root"
exec > >(tee -a "$log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

say "waiting for exact replicate3 first15 predecessor $predecessor"
while true; do
  active_state=$(systemctl show "$predecessor" --property=ActiveState --value)
  case "$active_state" in
    active|activating|deactivating) sleep 15 ;;
    inactive|failed) break ;;
    *) say "unexpected predecessor state $active_state" >&2; exit 1 ;;
  esac
done
[[ "$(systemctl show "$predecessor" --property=Result --value)" == success ]]
[[ -s "$predecessor_root/summary.json" && -s "$predecessor_root/SHA256SUMS" ]]
[[ "$(awk '{print $1}' "$predecessor_root/plan.SHA256")" == "$expected_predecessor_plan_sha" ]]
(
  cd "$predecessor_root"
  sha256sum -c SHA256SUMS >/dev/null
)
python3 - "$predecessor_root/summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if d.get("tasks") != 15 or d.get("queries") != 25 or d.get("protocol_audit_ok") is not True:
    raise SystemExit("replicate3 first15 completion/audit mismatch")
print("replicate3 first15 terminal and audited", d.get("official_top1_points"), d.get("strict_top1_points"))
PY

[[ ! -e "$plan" && ! -e "$state" && ! -e "$run_root/$experiment" ]]
[[ "$(sha256sum "$empty_nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ "$(sha256sum "$orchestrator" | awk '{print $1}')" == 82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4 ]]
[[ "$(sha256sum "$sandbox_auditor" | awk '{print $1}')" == 90790cb5906d341aca39b3afef397e699b5e9667e6f7c8a8121f181ef3165eea ]]
[[ "$(sha256sum "$rescorer" | awk '{print $1}')" == d0b358a3523760d5c725dcc9ef562b391b7a1746434b5dd9ae61173e28a64b5c ]]
[[ -x "$opencode_bin" && -x /usr/bin/bwrap ]]

if pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' | \
  grep -v -F "$0" | grep -q .; then
  say "an evaluator is unexpectedly active after predecessor exit" >&2
  pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' || true
  exit 1
fi
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
current=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$current" == qwen38-nvfp4 ]]
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader >"$run_root/server_gpu_ready.csv"

visible_lpt=$(python3 - "$challenge" "$second15" "$run_root/admission_order.json" <<'PY'
import json, pathlib, sys
challenge_path, task_csv, receipt_path = sys.argv[1:]
tasks = task_csv.split(",")
challenges = json.load(open(challenge_path))

def cells(grid):
    return sum(len(row) for row in grid) if isinstance(grid, list) else 0

def cost(task):
    train = list(task.get("train") or [])
    test = list(task.get("test") or [])
    count = sum(cells(pair.get("input")) + cells(pair.get("output")) for pair in train if isinstance(pair, dict))
    count += sum(cells(pair.get("input")) for pair in test if isinstance(pair, dict))
    return count, len(train) + len(test), len(test)

ordered = sorted(tasks, key=lambda task_id: (cost(challenges[task_id]), task_id), reverse=True)
receipt = {
    "format_version": 1,
    "policy": "visible-cell-count-lpt-v1",
    "label_safe": True,
    "test_outputs_used": False,
    "task_ids": ordered,
    "visible_costs": {task_id: list(cost(challenges[task_id])) for task_id in ordered},
}
pathlib.Path(receipt_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(",".join(ordered))
PY
)
[[ "$visible_lpt" == "$expected_visible_lpt" ]]

python3 - "$plan" "$experiment" "$visible_lpt" <<'PY'
import json, pathlib, sys
path, experiment, task_csv = sys.argv[1:]
argv = [
    "/usr/bin/python3", "-u", "scripts/run_nvarc_opencode_fallback.py",
    "--challenges", "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json",
    "--nvarc-submission", "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json",
    "--base-url", "http://127.0.0.1:8000",
    "--model-id", "qwen38-nvfp4",
    "--opencode-variant", "xhigh",
    "--context-size", "65536",
    "--output-limit", "32768",
    "--stage-timeout", "14400",
    "--precommit-timeout", "14400",
    "--recovery-timeout", "1",
    "--final-candidate-timeout", "1",
    "--reconcile-output-limit", "12288",
    "--reconcile-timeout", "900",
    "--precommit-reasoning-budget", "8192",
    "--precommit-unrestricted-reasoning",
    "--no-precommit-format-repair",
    "--precommit-output-limit", "32768",
    "--direct-output-limit", "8192",
    "--direct-candidate-output-limit", "12288",
    "--final-candidate-reasoning-budget", "2048",
    "--airv-mode", "single",
    "--opencode-bin", "/home/ubuntu/.opencode/bin/opencode",
    "--bwrap-bin", "/usr/bin/bwrap",
    "--opencode-sandbox",
    "--sandbox-network-mode", "isolated",
]
plan = {
    "format_version": 1,
    "target_concurrency": 8,
    "experiments": [{"name": experiment, "task_ids": task_csv.split(","), "argv": argv}],
}
pathlib.Path(path).write_text(json.dumps(plan, indent=2) + "\n")
PY
sha256sum "$plan" >"$run_root/plan.SHA256"

python3 - "$run_root/dashboard_settings.json" "$plan" <<'PY'
import hashlib, json, pathlib, sys
output_path, plan_path = sys.argv[1:]
plan_bytes = pathlib.Path(plan_path).read_bytes()
settings = {
    "index_title": "GH200A Qwen3.8 xhigh pre32K c8 visible-LPT replicate3 second15",
    "concurrency": 8,
    "context_size": 65536,
    "output_limit": 32768,
    "stage_timeout": 14400,
    "precommit_timeout": 14400,
    "precommit_output_limit": 32768,
    "precommit_reasoning_budget": 8192,
    "precommit_unrestricted_reasoning": True,
    "precommit_format_repair": False,
    "recovery_timeout": 1,
    "final_candidate_timeout": 1,
    "direct_output_limit": 8192,
    "direct_candidate_output_limit": 12288,
    "final_candidate_reasoning_budget": 2048,
    "airv_mode": "single",
    "airv_views": ["identity"],
    "sandbox_network_mode": "isolated",
    "task_selection": "arc2_holdout30_second15_visible_cell_count_lpt",
    "planned_task_count": 15,
    "planned_query_count": 25,
    "candidate_role": "independent_top2_replicate",
    "plan_file_sha256": hashlib.sha256(plan_bytes).hexdigest(),
}
pathlib.Path(output_path).write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
PY
chown -R ubuntu:ubuntu "$run_root" "$plan"

say "launching complementary second15 xhigh pre32K c8 replicate3"
cd "$repo"
/usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u "$orchestrator" \
  --plan "$plan" \
  --output-root "$run_root" \
  --state "$state" \
  --pid-file "$run_root/orchestrator.pid" \
  --poll-seconds 2

python3 - "$state" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in (state.get("jobs") or {}).values()]
if len(statuses) != 15 or any(status != "complete" for status in statuses):
    raise SystemExit(f"replicate3 second15 did not naturally complete: {statuses}")
print("replicate3 second15 naturally complete: 15/15")
PY

records=$run_root/$experiment/aggregate.records.json
[[ -s "$records" ]]
python3 "$sandbox_auditor" \
  --records "$records" \
  --challenges "$challenge" \
  --scratch-root "$run_root/$experiment" \
  --runtime-tool "$runtime_tool" \
  --output "$run_root/independent_protocol_audit.json"
python3 "$rescorer" \
  --records "$records" \
  --solutions "$solutions" \
  --orchestrator-state "$state" \
  --output "$run_root/independent_score.json"

python3 - "$run_root/independent_protocol_audit.json" "$run_root/independent_score.json" "$run_root/summary.json" <<'PY'
import json, pathlib, sys
audit_path, score_path, output_path = sys.argv[1:]
audit = json.load(open(audit_path))
score = json.load(open(score_path))
if audit.get("clean") is not True or audit.get("task_count") != 15 or audit.get("record_count") != 25:
    raise SystemExit("protocol audit failed or has incomplete coverage")
if score.get("task_count") != 15 or score.get("query_count") != 25:
    raise SystemExit("score coverage mismatch")
wall = float(score.get("orchestrator_wall_seconds") or 0)
summary = {
    "format_version": 1,
    "protocol": "qwen38_xhigh_pre32k_c8_visible_lpt_independent_replicate3_second15_strict_sandbox",
    "tasks": score["task_count"],
    "queries": score["query_count"],
    "wall_seconds": wall,
    "exact_tasks_top1": score["fully_solved_tasks_top1"],
    "exact_tasks_top2": score["fully_solved_tasks_top2"],
    "exact_tasks_top1_per_hour": score["fully_solved_tasks_top1"] * 3600 / wall if wall else 0.0,
    "exact_tasks_top2_per_hour": score["fully_solved_tasks_top2"] * 3600 / wall if wall else 0.0,
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "strict_top1_points": score["strict_top1_points"],
    "strict_top2_points": score["strict_top2_points"],
    "error_queries": score["error_queries"],
    "protocol_audit_ok": True,
}
pathlib.Path(output_path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, sort_keys=True))
PY

(
  cd "$run_root"
  sums_tmp=$(mktemp /tmp/arc-qwen38-replicate3-second15-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS ! -name transition.log -print0 | \
    sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
say "Qwen3.8 visible-LPT replicate3 second15 is terminal, audited, and archived in place"
