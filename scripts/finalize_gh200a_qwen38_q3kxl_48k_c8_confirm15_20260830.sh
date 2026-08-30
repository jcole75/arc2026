#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q3kxl_48k_c8_confirm15_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q3kxl_48k_c8_confirm15_gh200a_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_q3kxl_48k_c8_confirm15_gh200a_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q3kxl_48k_c8_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
q4_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
q4_score=$q4_archive/independent_score.json
q8_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
q8_score=$q8_archive/independent_score.json
stop_gate_correction=$repo/eval_out/qwen38_q3kxl_48k_c8_confirm15_stop_gate_correction_20260830.json
server_unit=arc-gh200a-qwen38-q3kxl-48k-c8-server-20260830.service
container=qwen38-opencode-precommit-fixed-c30
dashboard_unit=arc-dashboard-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_vllm() {
  say 'restoring preserved A vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
        "test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4"
      say 'preserved A vLLM is healthy again'
      return 0
    fi
    sleep 10
  done
  say 'preserved A vLLM did not return healthy within 20 minutes' >&2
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
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$q4_score" && -s "$q8_score" && -s "$stop_gate_correction" ]]
(cd "$q4_archive" && sha256sum -c --quiet SHA256SUMS)
(cd "$q8_archive" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for the Q3_K_XL 48K/c8 evaluator to finish or stop-gate'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -f '$remote_root/GENERATION_COMPLETE' || test -f '$remote_root/STOPPED_EARLY.json'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager -n 500" \
      >/tmp/qwen38-q3kxl-48k-c8-server-failed.log || true
    restore_vllm
    say 'Q3_K_XL 48K/c8 generation failed; server log preserved in /tmp' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-q3kxl-48k-c8-finalize.XXXXXX)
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
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 10 http://127.0.0.1:8001/props" >"$work/server_props_terminal.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 10 http://127.0.0.1:8001/metrics" >"$work/server_metrics_terminal.txt"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo journalctl -u '$server_unit' --no-pager" >"$work/server_journal.log"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$stop_gate_correction" \
  scripts/launch_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh \
  scripts/guard_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh \
  scripts/finalize_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"
cp --reflink=auto "$q4_score" "$work/q4kv_c8_reference_score.json"
cp --reflink=auto "$q8_score" "$work/q8kv_c4_reference_score.json"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" \
  --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
sandbox_rc=$?
set -e
if [[ "$sandbox_rc" -ne 0 && ! -e "$work/run/STOPPED_EARLY.json" ]]; then exit "$sandbox_rc"; fi
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel dev --output "$work/static_protocol_audit.json" >/dev/null

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" \
  "$work/static_protocol_audit.json" "$q4_score" "$q8_score" "$work/topology_comparison.json" \
  "$work/server_props_terminal.json" "$work/run/L4_MEMORY_PREFLIGHT.json" \
  "$work/run/STOPPED_EARLY.json" <<'PY'
import datetime, json, os, pathlib, sys
q3=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3]))
q4=json.load(open(sys.argv[4])); q8=json.load(open(sys.argv[5])); props=json.load(open(sys.argv[7])); preflight=json.load(open(sys.argv[8]))
stopped_early=os.path.exists(sys.argv[9])
if stopped_early:
    if not (8 <= q3.get('task_count',0) < 15):
        raise SystemExit(f"stop-gated task count outside [8,15): {q3.get('task_count')}")
elif q3.get('task_count') != 15 or q3.get('query_count') != 25:
    raise SystemExit('full Q3 arm is incomplete')
if q3.get('protocol_clean_tasks') != q3.get('task_count'):
    raise SystemExit('not every completed task is protocol-clean')
if q3.get('successful_forbidden_executions') != 0:
    raise SystemExit('independent scorer found forbidden execution')
if (sandbox.get('tool_trace_audit') or {}).get('successful_forbidden_count') != 0:
    raise SystemExit('sandbox audit found successful forbidden access')
if (sandbox.get('workspace_audit') or {}).get('issue_count',0) != 0:
    raise SystemExit('sandbox workspace audit found an issue')
if not (sandbox.get('runtime_tool_audit') or {}).get('clean'):
    raise SystemExit('runtime tool audit is not clean')
if static.get('successful_forbidden_execution_count') not in (0,None):
    raise SystemExit('static audit found successful forbidden execution')
slots=int(props.get('total_slots') or props.get('n_parallel') or 0)
ctx=int(props.get('n_ctx') or props.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx) != (8,49152):
    raise SystemExit(f'terminal server topology mismatch: {(slots,ctx)}')
if preflight != {'context_per_slot':49152,'hbm_limit_mib':23000,'hbm_used_mib':preflight.get('hbm_used_mib'),'passed':True,'total_slots':2}:
    raise SystemExit(f'L4 memory preflight invalid: {preflight}')
ids={row['task_id'] for row in q3.get('tasks',[])}
matched_q4=[row for row in q4.get('tasks',[]) if row.get('task_id') in ids]
matched_q8=[row for row in q8.get('tasks',[]) if row.get('task_id') in ids]
q4_official=sum(float(row.get('top2_points',0)) for row in matched_q4)
q4_strict=sum(float(row.get('top2_points',0)) for row in matched_q4 if row.get('strict_admitted',False))
ref_official=sum(float(row.get('top2_points',0)) for row in matched_q8)
ref_strict=sum(float(row.get('top2_points',0)) for row in matched_q8 if row.get('strict_admitted',False))
wall=float(q3.get('orchestrator_wall_seconds') or 0.0)
if stopped_early and wall <= 0:
    records=json.load(open(pathlib.Path(sys.argv[1]).parent/'run'/'final.records.json'))
    stop=json.load(open(sys.argv[9]))
    started=float((records.get('metadata') or {}).get('started_unix') or 0.0)
    stopped_at=datetime.datetime.fromisoformat(stop['created_at'].replace('Z','+00:00')).timestamp()
    wall=max(0.0,stopped_at-started)
summary={
    'protocol':'qwen38-q3kxl-48k-c8-vs-q4-controls-confirm15-v2',
    'stopped_early':stopped_early,
    'q3_48k_c8':{
        'task_count':q3['task_count'],
        'official_top2_points':q3['official_top2_points'],
        'strict_top2_points':q3['strict_top2_points'],
        'fully_solved_tasks_top2':q3['fully_solved_tasks_top2'],
        'wall_seconds':wall,
        'official_top2_points_per_hour':q3['official_top2_points']*3600.0/wall if wall else None,
    },
    'matched_q4_65k_c8_q4kv_reference':{
        'task_count':len(matched_q4),
        'official_top2_points':q4_official,
        'strict_top2_points':q4_strict,
    },
    'matched_q4_65k_c4_q8kv_reference':{
        'task_count':len(matched_q8),
        'official_top2_points':ref_official,
        'strict_top2_points':ref_strict,
    },
    'l4_memory_preflight':preflight,
    'server_topology':{'total_slots':slots,'context_per_slot':ctx},
    'gate':{
        'reference_minimum_met':ref_official >= 2.0,
        'official_ratio':q3['official_top2_points']/ref_official if ref_official else None,
        'strict_ratio':q3['strict_top2_points']/ref_strict if ref_strict else None,
        'stop_gate_triggered':stopped_early,
    },
}
json.dump(summary,open(sys.argv[6],'w'),indent=2,sort_keys=True)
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
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable Q3_K_XL 48K/c8 archive complete: $archive"
