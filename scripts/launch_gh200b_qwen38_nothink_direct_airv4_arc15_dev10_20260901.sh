#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${QWEN38_NOTHINK_AIRV_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-nothink-direct-airv4-arc15-dev10-20260901}
repo=/home/ubuntu/arc2026
plan=$bundle/plan.json
runner=$bundle/scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py
audit=$bundle/scripts/audit_airv_result.py
challenges=$bundle/data/arc15-hard51-80-challenges.json
solutions=$bundle/data/arc15-hard51-80-solutions.json
root=$repo/eval_out/qwen38_nothink_direct_airv4_arc15_hard51_60_dev10_gh200b_20260901
container=qwen38-nvfp4-opencode-taskgroup-c30
container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
tasks=task_51,task_52,task_53,task_54,task_55,task_56,task_57,task_58,task_59,task_60
views=identity,rot90,rot180,rot270

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$root" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 1b5525b241afa6fa256f7b12d8b8388b84cd8941f7311f276161b5ee8091df74 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == a17adaed57f4266a5383ff8e9d993561b1ba9a75afa4ec0ce595b2b58bd0336e ]]
[[ "$(sha256sum "$audit" | awk '{print $1}')" == 3a99b715b5ae6c4ad17c3c7e6a4faa61bb85bcf5fb2c3aac9a45ad2dbc4a1196 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 0d5f81a0b5655d507533f50762268c21a322d5468f1a81059eec24cc61691563 ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == f76036222bb0df919c36fef4048e590fd201cc29c67d8f816d9d75e2eccaa13f ]]

python3 - "$plan" "$challenges" "$solutions" <<'PY'
import json
import sys

plan, challenges, solutions = (json.load(open(path)) for path in sys.argv[1:])
expected = [f"task_{number}" for number in range(51, 61)]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("dev10 task IDs drift")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 10:
    raise SystemExit("dev10 query count drift")
if any(set(row) != {"input"} for task_id in expected for row in challenges[task_id]["test"]):
    raise SystemExit("challenge subset exposes labels")
if any(len(solutions[task_id]) != len(challenges[task_id]["test"]) for task_id in expected):
    raise SystemExit("solution dimensions drift")
stage = plan["candidate_stage"]
required = {
    "consensus_min_votes": 3,
    "parallel_workers": 8,
    "max_tokens": 4096,
    "reasoning_effort": "none",
    "reasoning_budget": -1,
    "reasoning_control": "none",
    "chat_template_thinking": "off",
    "tools_enabled": False,
    "solutions_deferred_until_all_rollouts_checkpointed": True,
}
for key, value in required.items():
    if stage[key] != value:
        raise SystemExit(f"candidate-stage drift: {key}")
if plan["label_safety"]["test_outputs_used_for_generation"] is not False:
    raise SystemExit("label-safety drift")
PY

for pattern in \
  '/scripts/run_architects_llada_ttt_curve\.py' \
  '/scripts/run_architects_llada_settings_grid\.py' \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/eval_qwen38_27b_arc2_holdout30_nested_airv\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator/trainer is active: $pattern" >&2
    exit 17
  fi
done
[[ "$(sudo -n docker inspect "$container" --format '{{.Id}} {{.State.Running}}')" == "$container_id true" ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
  python3 -c 'import json,sys; assert json.load(sys.stdin)["data"][0]["id"] == "qwen38-nvfp4"'
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_running\{.*\} 0(\.0)?$'
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_waiting\{.*\} 0(\.0)?$'

mkdir -p "$root"
cp "$plan" "$root/plan.json"
sudo -n docker inspect "$container" | tee "$root/VLLM_INSPECT.json" >/dev/null
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

timeout --signal=TERM --kill-after=60 1800 \
  python3 -u "$runner" \
  --base-url http://127.0.0.1:8000 \
  --model-name qwen38-nvfp4 \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --split-label arc15_hard51_60_dev10 \
  --task-ids "$tasks" \
  --output "$root/result.json" \
  --outer-views "$views" \
  --consensus-min-votes 3 \
  --defer-solutions-until-scoring \
  --parallel-workers 8 \
  --scratch-root "$root/scratch" \
  --root-path "$bundle" \
  --bwrap-bin /usr/bin/bwrap \
  --max-tokens 4096 \
  --timeout-s 600 \
  --wait-s 60 \
  --temperature 0 \
  --request-seed 20260901 \
  --reasoning-effort none \
  --reasoning-budget -1 \
  --reasoning-control none \
  --chat-template-thinking off \
  --no-tools >"$root/run.log" 2>&1

python3 "$audit" \
  --result "$root/result.json" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --expected-task-ids "$tasks" \
  --expected-views "$views" \
  --expected-consensus-min-votes 3 \
  --fail-on-forbidden-access \
  --output "$root/independent_airv_audit.json"

python3 - "$root/result.json" "$root/independent_airv_audit.json" "$plan" "$root/summary.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
audit = json.loads(Path(sys.argv[2]).read_text())
plan = json.loads(Path(sys.argv[3]).read_text())
records = result["records"]
accepted = [row for row in records if row.get("consensus_accepted")]
accepted_correct = sum(bool(row.get("top1_correct")) for row in accepted)
precision = accepted_correct / len(accepted) if accepted else None
summary = result["summary"]
gate = plan["promotion_gate"]
passed = bool(
    audit.get("ok") is True
    and len(accepted) >= int(gate["minimum_consensus_accepted_queries"])
    and precision is not None
    and precision >= float(gate["minimum_consensus_precision_on_dev"])
    and float(audit["scores"]["official_task_macro_points"]) >= float(gate["minimum_official_top2_points"])
    and float(summary["elapsed_s"]) <= float(gate["maximum_candidate_wall_seconds"])
)
out = {
    "status": "complete",
    "protocol": "reasoning_off_no_tools_direct_airv4",
    "label_safe": True,
    "task_count": 10,
    "query_count": 10,
    "official_top1_points": audit["scores"]["official_task_macro_points"],
    "official_top2_points": audit["scores"]["official_task_macro_points"],
    "fully_solved_tasks_top2": audit["scores"]["task_exact_top2"],
    "query_hits_top1": audit["scores"]["query_exact_top1"],
    "query_hits_top2": audit["scores"]["query_exact_top2"],
    "consensus_accepted_queries": len(accepted),
    "consensus_accepted_correct": accepted_correct,
    "consensus_precision": precision,
    "wall_seconds": summary["elapsed_s"],
    "promotion_gate_passed_before_xhigh_comparison": passed,
    "requires_xhigh_throughput_comparison": bool(passed),
}
Path(sys.argv[4]).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
say "reasoning-off direct AIRV4 dev10 complete"
