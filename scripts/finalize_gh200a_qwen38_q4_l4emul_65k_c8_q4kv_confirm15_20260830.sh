#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200a-qwen38-q4-l4emul-65k-c8-q4kv-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
q8_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
q8_score=$q8_archive/independent_score.json
server_unit=arc-gh200a-qwen38-q4-65k-c8-q4kv-server-20260830.service
container=qwen38-opencode-precommit-fixed-c30
dashboard_unit=arc-dashboard-gh200a-qwen38-q4-l4emul-65k-c8-q4kv-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  say 'restoring preserved A vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
        "test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4"
      say 'preserved A vLLM is healthy again'
      return 0
    fi
    sleep 10
  done
  return 1
}

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  restore_vllm
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$q8_score" ]]
(cd "$q8_archive" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for the Q4/q4-KV 65K/c8 evaluator to finish or stop-gate'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_root/GENERATION_COMPLETE' || test -f '$remote_root/STOPPED_EARLY.json'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager -n 500" \
      >/tmp/qwen38-q4-q4kv-c8-server-failed.log || true
    restore_vllm
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-q4-q4kv-c8-finalize.XXXXXX)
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
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:8001/props" >"$work/server_props_terminal.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:8001/metrics" >"$work/server_metrics_terminal.txt"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager" >"$work/server_journal.log"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$q8_score" \
  scripts/launch_gh200a_qwen38_q4_l4emul_65k_c8_q4kv_confirm15_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_q4_l4emul_65k_c8_q4kv_confirm15_20260830.sh \
  scripts/guard_gh200a_qwen38_q4_l4emul_65k_c8_q4kv_confirm15_20260830.sh \
  scripts/finalize_gh200a_qwen38_q4_l4emul_65k_c8_q4kv_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" --scratch-root "$work/run/scratch" \
  --runtime-tool "$runtime_tool" --output "$work/sandbox_audit.json"
sandbox_rc=$?
set -e
if [[ "$sandbox_rc" -ne 0 && ! -e "$work/run/STOPPED_EARLY.json" ]]; then exit "$sandbox_rc"; fi
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" --panel-manifest "$panel" \
  --panel dev --output "$work/static_protocol_audit.json" >/dev/null

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" \
  "$work/static_protocol_audit.json" "$q8_score" "$work/topology_comparison.json" \
  "$work/server_props_terminal.json" "$work/run/L4_MEMORY_PREFLIGHT.json" \
  "$work/run/STOPPED_EARLY.json" "$work/run/final.records.json" <<'PY'
import datetime, json, os, sys
q4kv=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3]))
q8=json.load(open(sys.argv[4])); props=json.load(open(sys.argv[6])); preflight=json.load(open(sys.argv[7]))
stopped=os.path.exists(sys.argv[8])
if stopped:
    if not (8 <= q4kv.get('task_count',0) < 15): raise SystemExit('bad stop-gated task count')
elif q4kv.get('task_count') != 15 or q4kv.get('query_count') != 25:
    raise SystemExit('full q4-KV arm is incomplete')
if q4kv.get('protocol_clean_tasks') != q4kv.get('task_count') or q4kv.get('successful_forbidden_executions') != 0:
    raise SystemExit('score protocol audit failed')
if (sandbox.get('tool_trace_audit') or {}).get('successful_forbidden_count') != 0:
    raise SystemExit('sandbox audit found successful forbidden access')
if (sandbox.get('workspace_audit') or {}).get('issue_count',0) != 0 or not (sandbox.get('runtime_tool_audit') or {}).get('clean'):
    raise SystemExit('sandbox workspace/runtime audit failed')
if static.get('successful_forbidden_execution_count') not in (0,None):
    raise SystemExit('static audit found successful forbidden execution')
slots=int(props.get('total_slots') or props.get('n_parallel') or 0)
ctx=int(props.get('n_ctx') or props.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx) != (8,65536): raise SystemExit(f'bad terminal topology: {(slots,ctx)}')
if not preflight.get('passed') or preflight.get('total_slots') != 2 or preflight.get('context_per_slot') != 65536 or preflight.get('kv_cache') != 'q4_0' or preflight.get('hbm_used_mib',999999) > 23000:
    raise SystemExit(f'bad L4 memory preflight: {preflight}')
ids={row['task_id'] for row in q4kv.get('tasks',[])}
matched=[row for row in q8.get('tasks',[]) if row.get('task_id') in ids]
ref_official=sum(float(row.get('top2_points',0)) for row in matched)
ref_strict=sum(float(row.get('top2_points',0)) for row in matched if row.get('strict_admitted',False))
wall=float(q4kv.get('orchestrator_wall_seconds') or 0.0)
if stopped and wall <= 0:
    metadata=(json.load(open(sys.argv[9])).get('metadata') or {})
    started=float(metadata.get('started_unix') or 0.0)
    stopped_at=datetime.datetime.fromisoformat(json.load(open(sys.argv[8]))['created_at'].replace('Z','+00:00')).timestamp()
    wall=max(0.0,stopped_at-started)
summary={
  'protocol':'qwen38-q4-65k-c8-q4kv-vs-65k-c4-q8kv-v1',
  'stopped_early':stopped,
  'q4kv_65k_c8':{
    'task_count':q4kv['task_count'],'official_top2_points':q4kv['official_top2_points'],
    'strict_top2_points':q4kv['strict_top2_points'],'fully_solved_tasks_top2':q4kv['fully_solved_tasks_top2'],
    'orchestrator_wall_seconds':wall,
    'official_top2_points_per_hour':q4kv['official_top2_points']*3600.0/wall if wall else None},
  'matched_q8kv_65k_c4_reference':{'task_count':len(matched),'official_top2_points':ref_official,'strict_top2_points':ref_strict},
  'l4_memory_preflight':preflight,'server_topology':{'total_slots':slots,'context_per_slot':ctx,'kv_cache':'q4_0'},
  'production_budget':{'hidden_tasks':120,'concurrency':8,'stage1800_worst_case_generation_hours':7.5},
  'gate':{'reference_minimum_met':ref_official>=2.0,
          'official_ratio':q4kv['official_top2_points']/ref_official if ref_official else None,
          'strict_ratio':q4kv['strict_top2_points']/ref_strict if ref_strict else None,
          'stop_gate_triggered':stopped}}
json.dump(summary,open(sys.argv[5],'w'),indent=2,sort_keys=True)
print(json.dumps(summary,indent=2,sort_keys=True))
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local --records "$work/run/final.records.json" --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" --challenges "$challenges" --solutions "$solutions" \
  --task-ids "$tasks" --output "$dashboard" \
  --reference-dashboard "$dashboard_dir/grouped-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.json" \
  --settings-json "$dashboard_settings" --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true

restore_vllm
audit_ok=true
# Preserve the complete, already-audited per-task workspace as one file so
# immutable archival on the NTFS volume does not stall on tiny-file writes.
if [[ -d "$work/run/scratch" ]]; then
  tar -C "$work/run" -czf "$work/run/scratch.tar.gz" scratch
  rm -rf -- "$work/run/scratch"
fi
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
say "immutable Q4/q4-KV 65K/c8 archive complete: $archive"
