#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_l4emul_32k_c8_confirm15_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_32k_c8_confirm15_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-qwen38-q4-l4emul-32k-c8-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_q4_l4emul_32k_c8_confirm15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q4_l4emul_32k_c8_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
control_score=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage1800_holdout15_c8_gh200a_20260829/independent_score.json
server_unit=arc-gh200b-qwen38-q4-l4emul-32k-c8-server-20260830.service
container=qwen38-nvfp4-opencode-taskgroup-c30
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_vllm() {
  say 'restoring preserved B vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
    sudo systemctl stop '$server_unit' 2>/dev/null || true
    sudo docker start '$container' >/dev/null
  "
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
        "test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4"
      say 'preserved B vLLM is healthy again'
      return 0
    fi
    sleep 10
  done
  say 'preserved B vLLM did not return healthy within 20 minutes' >&2
  return 1
}

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  restore_vllm
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$control_score" ]]

say 'waiting for the Q4 L4-emulation evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_root/GENERATION_COMPLETE' || test -f '$remote_root/STOPPED_EARLY.json'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "sudo journalctl -u '$server_unit' --no-pager -n 500" \
      > /tmp/qwen38-q4-l4emul-32k-c8-server-failed.log || true
    restore_vllm
    say 'Q4 L4-emulation generation failed; server log preserved in /tmp' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-q4-l4emul-confirm15-finalize.XXXXXX)
archive_stage=
audit_ok=false
cleanup() {
  if [[ "$audit_ok" != true ]]; then restore_vllm || true; fi
  if [[ -n "${work:-}" && -d "$work" ]]; then rm -rf -- "$work"; fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then rm -rf -- "$archive_stage"; fi
}
trap cleanup EXIT

mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
if [[ -s "$work/run/server_props_stopgate.json" ]]; then
  cp --reflink=auto "$work/run/server_props_stopgate.json" "$work/server_props_terminal.json"
else
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "curl -fsS --max-time 10 http://127.0.0.1:8001/props" >"$work/server_props_terminal.json"
fi
if [[ -s "$work/run/server_metrics_stopgate.txt" ]]; then
  cp --reflink=auto "$work/run/server_metrics_stopgate.txt" "$work/server_metrics_terminal.txt"
else
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "curl -fsS --max-time 10 http://127.0.0.1:8001/metrics" >"$work/server_metrics_terminal.txt"
fi
if [[ -s "$work/run/server_journal_stopgate.log" ]]; then
  cp --reflink=auto "$work/run/server_journal_stopgate.log" "$work/server_journal.log"
else
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo journalctl -u '$server_unit' --no-pager" >"$work/server_journal.log"
fi
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$control_score" \
  scripts/launch_gh200b_qwen38_q4_l4emul_32k_c8_confirm15_20260830.sh \
  scripts/wait_launch_gh200b_qwen38_q4_l4emul_32k_c8_confirm15_20260830.sh \
  scripts/finalize_gh200b_qwen38_q4_l4emul_32k_c8_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py \
  "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" \
  --solutions "$solutions" \
  --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$work/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
sandbox_audit_rc=$?
set -e
if [[ "$sandbox_audit_rc" -ne 0 && ! -e "$work/run/STOPPED_EARLY.json" ]]; then
  exit "$sandbox_audit_rc"
fi
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --panel dev \
  --output "$work/static_protocol_audit.json" >/dev/null
python3 - "$work/independent_score.json" "$work/sandbox_audit.json" "$work/static_protocol_audit.json" "$control_score" "$work/topology_comparison.json" "$work/server_props_terminal.json" <<'PY'
import json, os, sys
q4=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3])); control=json.load(open(sys.argv[4])); props=json.load(open(sys.argv[6]))
stopped_early=os.path.exists(os.path.join(os.path.dirname(sys.argv[1]),"run","STOPPED_EARLY.json"))
expected={"successful_forbidden_executions":0}
if stopped_early:
    if not (8 <= q4.get("task_count",0) < 15):
        raise SystemExit(f"stop-gated task count outside [8,15): {q4.get('task_count')}")
    expected["protocol_clean_tasks"]=q4["task_count"]
else:
    expected.update({"task_count":15,"query_count":25,"protocol_clean_tasks":15})
for key,value in expected.items():
    if q4.get(key) != value:
        raise SystemExit(f"Q4 topology audit failed {key}: {q4.get(key)} != {value}")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("sandbox audit found successful forbidden access")
if (sandbox.get("workspace_audit") or {}).get("issue_count",0) != 0:
    raise SystemExit("sandbox workspace audit found an issue")
if not (sandbox.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("runtime tool audit is not clean")
if static.get("successful_forbidden_execution_count") not in (0, None):
    raise SystemExit("static audit found successful forbidden execution")
slots=int(props.get("total_slots") or props.get("n_parallel") or 0)
ctx=int(props.get("n_ctx") or props.get("default_generation_settings",{}).get("n_ctx") or 0)
if (slots,ctx) != (8,32768):
    raise SystemExit(f"terminal server topology mismatch: {(slots,ctx)}")
def arm(score, name):
    wall=score.get("orchestrator_wall_seconds") or score.get("wall_seconds")
    points=score["official_top2_points"]
    return {"name":name,"official_top2_points":points,"strict_top2_points":score["strict_top2_points"],"fully_solved_tasks_top2":score["fully_solved_tasks_top2"],"wall_seconds":wall,"official_top2_points_per_hour":points*3600.0/wall if wall else None}
matched_ids={row["task_id"] for row in q4.get("tasks",[])}
matched_rows=[row for row in control.get("tasks",[]) if row.get("task_id") in matched_ids]
matched_official=sum(float(row.get("top2_points",0)) for row in matched_rows)
matched_strict=sum(float(row.get("top2_points",0)) for row in matched_rows if row.get("strict_admitted",False))
summary={"protocol":"qwen38-q4-l4emul-vs-nvfp4-confirm15-v1","stopped_early":stopped_early,"q4_32k_c8":arm(q4,"Q4 32K/request c8"),"nvfp4_matched_control":{"task_count":len(matched_rows),"official_top2_points":matched_official,"strict_top2_points":matched_strict},"server_topology":{"total_slots":slots,"context_per_slot":ctx},"interpretation":"The Q4 arm is scored only on completed tasks; GH200 throughput is directional for four-L4 deployment."}
summary["gate"]={"reference_minimum_met":matched_official >= 2.0,"official_ratio":q4["official_top2_points"]/matched_official if matched_official else None,"strict_ratio":q4["strict_top2_points"]/matched_strict if matched_strict else None,"stop_gate_triggered":stopped_early}
json.dump(summary,open(sys.argv[5],"w"),indent=2,sort_keys=True)
print(json.dumps(summary,indent=2,sort_keys=True))
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records "$work/run/final.records.json" \
  --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --output "$dashboard" \
  --settings-json "$dashboard_settings" \
  --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"

restore_vllm
audit_ok=true
touch "$work/AUDIT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)

archive_stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$archive_stage/"
(cd "$archive_stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive_stage"
mv "$archive_stage" "$archive"
archive_stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable Q4 L4-emulation archive complete: $archive"
