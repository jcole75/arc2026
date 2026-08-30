#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/arc2026
plan=$repo/eval_out/gh200b_qwen38_xhigh_pre32k_c8_visible_lpt_replicate4_holdout15_plan_20260828.json
expected_plan_sha=7246c3b16c9f6e53a61919f12626f7d3bd9de5040af2d4b4615c7f3d405d3134
run_root=$repo/eval_out/qwen38_27b_nvfp4_xhigh_pre32k_c8_visible_lpt_replicate4_holdout15_gh200b_20260828
experiment=xhigh_pre32k_visible_lpt_replicate4_holdout15
state=$run_root/orchestrator.state.json
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
qwen36_receipt=$repo/eval_out/qwen36_35b_a3b_nothink_codeonly_ctx16k_c8_holdout15_gh200b_20260828/registered_stop_receipt.json
empty_nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
orchestrator=$repo/scripts/orchestrate_opencode_experiment_queue.py
sandbox_auditor=$repo/scripts/audit_opencode_sandbox_run_20260828.py
rescorer=$repo/scripts/independent_rescore_opencode_records_20260828.py
runtime_tool=$repo/src/modules/arc_tools.py

mkdir -p "$run_root"
exec > >(tee -a "$run_root/transition.log") 2>&1

python3 - "$qwen36_receipt" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
if d.get("gate_crossed") is not True or int(d.get("matched_tasks") or 0) < 8:
    raise SystemExit("Qwen3.6 stop receipt mismatch")
if float(d.get("reference_top1_points") or 0) < 2 or float(d.get("historical_ease_ratio") or 0) < 0.8:
    raise SystemExit("Qwen3.6 stop gate evidence mismatch")
if float(d.get("top1_ratio") if d.get("top1_ratio") is not None else 1) >= 0.5:
    raise SystemExit("Qwen3.6 top1 ratio did not cross gate")
if float(d.get("top2_ratio") if d.get("top2_ratio") is not None else 1) >= 0.5:
    raise SystemExit("Qwen3.6 top2 ratio did not cross gate")
print("verified Qwen3.6 registered stop receipt")
PY

[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$empty_nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ "$(sha256sum "$orchestrator" | awk '{print $1}')" == 82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4 ]]
[[ "$(sha256sum "$sandbox_auditor" | awk '{print $1}')" == 90790cb5906d341aca39b3afef397e699b5e9667e6f7c8a8121f181ef3165eea ]]
[[ "$(sha256sum "$rescorer" | awk '{print $1}')" == d0b358a3523760d5c725dcc9ef562b391b7a1746434b5dd9ae61173e28a64b5c ]]
[[ ! -e "$state" && ! -e "$run_root/$experiment" ]]

if pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' | \
  grep -v -F "$0" | grep -q .; then
  echo "another evaluator is active; refusing replicate4 launch" >&2
  exit 1
fi
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model_id" == qwen38-nvfp4 ]]

python3 - "$run_root/dashboard_settings.json" "$plan" <<'PY'
import hashlib,json,pathlib,sys
out,plan_path=sys.argv[1:]
b=pathlib.Path(plan_path).read_bytes()
d={
  "index_title":"GH200B Qwen3.8 xhigh pre32K c8 visible-LPT replicate4 holdout15",
  "concurrency":8,"context_size":65536,"output_limit":32768,
  "precommit_reasoning_budget":8192,"precommit_unrestricted_reasoning":True,
  "precommit_output_limit":32768,"precommit_timeout":14400,"stage_timeout":14400,
  "airv_mode":"single","airv_views":["identity"],"sandbox_network_mode":"isolated",
  "task_selection":"arc2_holdout30_first15_visible_cell_count_lpt",
  "planned_task_count":15,"planned_query_count":25,
  "candidate_role":"independent_top2_replicate",
  "plan_file_sha256":hashlib.sha256(b).hexdigest(),
}
pathlib.Path(out).write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
PY
sha256sum "$plan" >"$run_root/plan.SHA256"
chown -R ubuntu:ubuntu "$run_root" "$plan"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader >"$run_root/server_gpu_ready.csv"

echo "[$(date -u +%FT%TZ)] launching Qwen3.8 xhigh replicate4 first15"
cd "$repo"
/usr/sbin/runuser -u ubuntu -- /usr/bin/python3 -u "$orchestrator" \
  --plan "$plan" --output-root "$run_root" --state "$state" \
  --pid-file "$run_root/orchestrator.pid" --poll-seconds 2

python3 - "$state" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); s=[x.get("status") for x in d.get("jobs",{}).values()]
if len(s)!=15 or any(x!="complete" for x in s): raise SystemExit(f"replicate4 incomplete: {s}")
PY
records=$run_root/$experiment/aggregate.records.json
python3 "$sandbox_auditor" --records "$records" --challenges "$challenge" --scratch-root "$run_root/$experiment" --runtime-tool "$runtime_tool" --output "$run_root/independent_protocol_audit.json"
python3 "$rescorer" --records "$records" --solutions "$solutions" --orchestrator-state "$state" --output "$run_root/independent_score.json"
python3 - "$run_root/independent_protocol_audit.json" "$run_root/independent_score.json" "$run_root/summary.json" <<'PY'
import json,pathlib,sys
a=json.load(open(sys.argv[1])); s=json.load(open(sys.argv[2])); wall=float(s.get("orchestrator_wall_seconds") or 0)
if a.get("clean") is not True or a.get("task_count")!=15 or a.get("record_count")!=25: raise SystemExit("audit mismatch")
if s.get("task_count")!=15 or s.get("query_count")!=25: raise SystemExit("score coverage mismatch")
d={"format_version":1,"protocol":"qwen38_xhigh_pre32k_c8_visible_lpt_independent_replicate4_strict_sandbox","tasks":15,"queries":25,"wall_seconds":wall,"exact_tasks_top1":s["fully_solved_tasks_top1"],"exact_tasks_top2":s["fully_solved_tasks_top2"],"official_top1_points":s["official_top1_points"],"official_top2_points":s["official_top2_points"],"strict_top1_points":s["strict_top1_points"],"strict_top2_points":s["strict_top2_points"],"error_queries":s["error_queries"],"protocol_audit_ok":True}
d["exact_tasks_top1_per_hour"]=d["exact_tasks_top1"]*3600/wall if wall else 0
pathlib.Path(sys.argv[3]).write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
print(json.dumps(d,sort_keys=True))
PY
(
  cd "$run_root"
  tmp=$(mktemp /tmp/qwen38-replicate4-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS ! -name transition.log -print0 | sort -z | xargs -0 sha256sum >"$tmp"
  mv "$tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
echo "[$(date -u +%FT%TZ)] replicate4 terminal, audited, and checksummed"
