#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_q8kv_65k_c5_confirm15_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_c5_confirm15_gh200a_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200a-qwen38-q4-q8kv-65k-c5-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_q4_q8kv_65k_c5_confirm15_gh200a_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q4_q8kv_65k_c5_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
q8_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
q4_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
c8_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_49k_c8_confirm15_gh200a_20260830
server_unit=arc-gh200a-qwen38-q4-q8kv-65k-c5-server-20260830.service
container=qwen38-opencode-precommit-fixed-c30
dashboard_unit=arc-dashboard-gh200a-qwen38-q4-q8kv-65k-c5-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  say 'restoring preserved A vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4"
      say 'preserved A vLLM is healthy again'
      return 0
    fi
    sleep 10
  done
  return 1
}

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then (cd "$archive" && sha256sum -c --quiet SHA256SUMS); restore_vllm; exit 0; fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$dashboard_settings" ]]
(cd "$q8_archive" && sha256sum -c --quiet SHA256SUMS)
(cd "$q4_archive" && sha256sum -c --quiet SHA256SUMS)
(cd "$c8_archive" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for the q8-KV 65K c5 evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager -n 500" >/tmp/qwen38-q4-q8kv-65k-c5-server-failed.log || true
    restore_vllm
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-q4-q8kv-65k-c5-finalize.XXXXXX)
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
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:8001/props" >"$work/server_props_terminal.json"; then
  cp --reflink=auto "$work/run/server_props_start.json" "$work/server_props_terminal.json"
  printf 'terminal q8-KV server already stopped; immutable start props retained\n' >"$work/server_props_terminal_source.txt"
fi
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:8001/metrics" >"$work/server_metrics_terminal.txt"; then
  printf 'terminal q8-KV server already stopped before metric recollection\n' >"$work/server_metrics_terminal.txt"
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager" >"$work/server_journal.log"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" \
  scripts/build_gh200a_llamacpp_fe8156f78_allquants_sm90_20260830.sh \
  scripts/launch_gh200a_qwen38_q4_q8kv_65k_c5_confirm15_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_q4_q8kv_65k_c5_confirm15_20260830.sh \
  scripts/guard_gh200a_qwen38_q4_q8kv_65k_c5_confirm15_20260830.sh \
  scripts/finalize_gh200a_qwen38_q4_q8kv_65k_c5_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"
cp --reflink=auto "$q8_archive/independent_score.json" "$work/q8kv_c4_reference_score.json"
cp --reflink=auto "$q4_archive/independent_score.json" "$work/q4kv_c8_reference_score.json"
cp --reflink=auto "$c8_archive/independent_score.json" "$work/q8kv_49k_c8_reference_score.json"

.venv/bin/python scripts/independent_rescore_opencode_records.py --records "$work/run/final.records.json" --solutions "$solutions" --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" --output "$work/sandbox_audit.json"
sandbox_audit_rc=$?
.venv/bin/python scripts/audit_arc2_skill_v2_code.py --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel dev --output "$work/static_protocol_audit.json" >/dev/null
static_audit_rc=$?
set -e
printf '%s\n' "$sandbox_audit_rc" >"$work/sandbox_audit_exit.txt"
printf '%s\n' "$static_audit_rc" >"$work/static_protocol_audit_exit.txt"
python3 - "$work/run" "$work/sandbox_audit.json" "$sandbox_audit_rc" \
  "$work/static_protocol_audit.json" "$static_audit_rc" "$panel" <<'PY'
import json, pathlib, sys
run = pathlib.Path(sys.argv[1])
sandbox = json.load(open(sys.argv[2]))
sandbox_rc = int(sys.argv[3])
static = json.load(open(sys.argv[4]))
static_rc = int(sys.argv[5])
panel = json.load(open(sys.argv[6]))
selected = set(panel['dev_task_ids'])
records = json.load(open(run / 'final.records.json'))
rows = records.get('records', records) if isinstance(records, dict) else records
completed = {row['task_id'] for row in rows}
missing = selected - completed
stopped = (run / 'STOPPED_EARLY.json').exists()
if not stopped:
    if sandbox_rc or static_rc or not sandbox.get('clean') or not static.get('clean'):
        raise SystemExit('full-run sandbox/static audit failed')
else:
    if not (8 <= len(completed) < len(selected)):
        raise SystemExit('invalid stop-gated completed-task count')
    workspace = sandbox.get('workspace_audit') or {}
    tool = sandbox.get('tool_trace_audit') or {}
    runtime = sandbox.get('runtime_tool_audit') or {}
    if workspace.get('issue_count', 0) != 0 or not runtime.get('clean') or tool.get('successful_forbidden_count') != 0:
        raise SystemExit('stop-gated sandbox audit found a real violation')
    if set(workspace.get('skipped_unrecorded_workspace_task_ids') or []) != missing:
        raise SystemExit('sandbox skipped-task set does not match registered early stop')
    issues = static.get('issues') or []
    if {issue.get('kind') for issue in issues} - {'record_task_manifest_mismatch', 'missing_solver_source'}:
        raise SystemExit('stop-gated static audit found an unexpected issue')
    source_missing = {issue.get('task_id') for issue in issues if issue.get('kind') == 'missing_solver_source'}
    if source_missing != missing:
        raise SystemExit('static missing-source set does not match registered early stop')
    manifest_issues = [issue for issue in issues if issue.get('kind') == 'record_task_manifest_mismatch']
    if len(manifest_issues) != 1 or set(manifest_issues[0].get('observed') or []) != completed or set(manifest_issues[0].get('expected') or []) != selected:
        raise SystemExit('static manifest mismatch is not the registered early-stop subset')
    if static.get('solution_file_read') or not static.get('test_grid_literals_checked') or not static.get('test_index_branches_checked'):
        raise SystemExit('stop-gated static label-safety checks failed')
print(json.dumps({'stopped_early': stopped, 'completed_tasks': len(completed), 'unrun_tasks': len(missing),
                  'sandbox_audit_rc': sandbox_rc, 'static_audit_rc': static_rc}, sort_keys=True))
PY
say 'independent score and protocol audits reproduced'

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" "$work/static_protocol_audit.json" \
  "$q8_archive/independent_score.json" "$q4_archive/independent_score.json" "$c8_archive/independent_score.json" \
  "$work/server_props_terminal.json" "$work/run/Q8KV65KC5_SELECTED.json" "$work/run/BUILD_RECEIPT.json" \
  "$work/topology_comparison.json" <<'PY'
import json,sys
candidate=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3]))
q8=json.load(open(sys.argv[4])); q4=json.load(open(sys.argv[5])); c8=json.load(open(sys.argv[6])); props=json.load(open(sys.argv[7])); sel=json.load(open(sys.argv[8])); receipt=json.load(open(sys.argv[9]))
stopped=__import__('pathlib').Path(sys.argv[1]).parent.joinpath('run','STOPPED_EARLY.json').exists()
if stopped:
    if not (8 <= candidate.get('task_count',0) < 15): raise SystemExit('bad stop-gated task count')
elif candidate.get('task_count')!=15 or candidate.get('query_count')!=25:
    raise SystemExit('q8-KV 65K arm incomplete')
if candidate.get('protocol_clean_tasks')!=candidate.get('task_count') or candidate.get('successful_forbidden_executions')!=0: raise SystemExit('score protocol audit failed')
if (sandbox.get('tool_trace_audit') or {}).get('successful_forbidden_count')!=0: raise SystemExit('sandbox audit found successful forbidden access')
if (sandbox.get('workspace_audit') or {}).get('issue_count',0)!=0 or not (sandbox.get('runtime_tool_audit') or {}).get('clean'): raise SystemExit('sandbox workspace/runtime audit failed')
if static.get('successful_forbidden_execution_count') not in (0,None): raise SystemExit('static audit found successful forbidden execution')
selected=int(sel.get('selected_context_per_slot') or 0)
if selected!=65536: raise SystemExit('selection mismatch')
if sel.get('cache_type_k')!='q8_0' or sel.get('cache_type_v')!='q8_0': raise SystemExit('selection cache type mismatch')
if sel.get('source_q8kv_c4_score_sha256')!=__import__('hashlib').sha256(open(sys.argv[4],'rb').read()).hexdigest(): raise SystemExit('selection source hash mismatch')
slots=int(props.get('total_slots') or props.get('n_parallel') or 0); ctx=int(props.get('n_ctx') or props.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx)!=(5,selected): raise SystemExit(f'bad terminal topology: {(slots,ctx)}')
artifacts=receipt.get('artifacts') or {}
if receipt.get('source_commit')!='fe8156f789011f6ea0baf6917ea09f88b89d9554' or not receipt.get('ggml_cuda_fa_all_quants'): raise SystemExit('bad build receipt')
if not any(v.get('sha256')=='02ae10a95cfad81ab1abf1c83ff9599f06edd9bd446f49689a8a60b75ceeb67a' for v in artifacts.values()): raise SystemExit('bad CUDA library hash')
candidate_wall=float(candidate.get('orchestrator_wall_seconds') or 0.0)
if stopped and candidate_wall <= 0:
    import datetime, pathlib
    records=json.load(open(pathlib.Path(sys.argv[1]).parent/'run'/'final.records.json'))
    stop=json.load(open(pathlib.Path(sys.argv[1]).parent/'run'/'STOPPED_EARLY.json'))
    started=float((records.get('metadata') or {}).get('started_unix') or 0.0)
    stopped_at=datetime.datetime.fromisoformat(stop['created_at'].replace('Z','+00:00')).timestamp()
    candidate_wall=max(0.0,stopped_at-started)
def compact(x, wall_override=None):
 wall=float(wall_override if wall_override is not None else (x.get('orchestrator_wall_seconds') or 0.0))
 return {'official_top2_points':x['official_top2_points'],'strict_top2_points':x['strict_top2_points'],'fully_solved_tasks_top2':x['fully_solved_tasks_top2'],'orchestrator_wall_seconds':wall,'official_top2_points_per_hour':x['official_top2_points']*3600.0/wall if wall else None}
summary={'protocol':'qwen38-q4-q8kv-65k-c5-quality-comparison-v1','stopped_early':stopped,'q8kv_65k_c5':compact(candidate,candidate_wall),'q8kv_49k_c8_reference':compact(c8),'q4kv_c8_reference':compact(q4),'q8kv_c4_reference':compact(q8),'selected_context_per_slot':selected,'server_topology':{'total_slots':slots,'context_per_slot':ctx,'cache_type_k':'q8_0','cache_type_v':'q8_0'},'production_budget':{'hidden_tasks':120,'concurrency':5,'stage1800_worst_case_generation_hours':12.0}}
json.dump(summary,open(sys.argv[10],'w'),indent=2,sort_keys=True); print(json.dumps(summary,indent=2,sort_keys=True))
PY
say 'topology comparison validated'

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local --records "$work/run/final.records.json" --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" --output "$dashboard" \
  --reference-dashboard "$dashboard_dir/grouped-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.json" \
  --settings-json "$dashboard_settings" --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true
say 'immutable terminal dashboard regenerated'

restore_vllm
audit_ok=true
if [[ -d "$work/run/scratch" ]]; then tar -C "$work/run" -czf "$work/run/scratch.tar.gz" scratch; rm -rf -- "$work/run/scratch"; fi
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
say "immutable q8-KV 65K c5 archive complete: $archive"
