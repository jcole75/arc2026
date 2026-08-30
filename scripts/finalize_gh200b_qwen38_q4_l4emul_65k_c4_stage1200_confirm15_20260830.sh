#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_l4emul_65k_c4_stage1200_confirm15_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_stage1200_confirm15_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-qwen38-q4-l4emul-65k-c4-stage1200-confirm15-20260830.html
plan=$repo/docs/experiments/qwen38_q4_l4emul_65k_c4_stage1200_confirm15_gh200b_plan_20260830.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q4_l4emul_65k_c4_stage1200_confirm15_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
q4_1800_archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
q4_1800_score=$q4_1800_archive/independent_score.json
server_unit=arc-gh200b-qwen38-q4-l4emul-65k-c4-stage1200-server-20260830.service
container=qwen38-nvfp4-opencode-taskgroup-c30
dashboard_unit=arc-dashboard-gh200b-qwen38-q4-l4emul-65k-c4-stage1200-confirm15-20260830.service
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_vllm() {
  say 'restoring preserved B vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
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
[[ -s "$plan" && -s "$panel" && -s "$dashboard_settings" && -s "$q4_1800_score" ]]
(cd "$q4_1800_archive" && sha256sum -c --quiet SHA256SUMS)

say 'waiting for the Q4 65K/c4 1,200-second evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo journalctl -u '$server_unit' --no-pager -n 500" \
      >/tmp/qwen38-q4-stage1200-server-failed.log || true
    restore_vllm
    say 'Q4 stage1200 generation failed; server log preserved in /tmp' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-q4-stage1200-finalize.XXXXXX)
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
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" "$q4_1800_score" \
  scripts/launch_gh200b_qwen38_q4_l4emul_65k_c4_stage1200_confirm15_20260830.sh \
  scripts/wait_launch_gh200b_qwen38_q4_l4emul_65k_c4_stage1200_confirm15_20260830.sh \
  scripts/finalize_gh200b_qwen38_q4_l4emul_65k_c4_stage1200_confirm15_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" \
  --output "$work/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel dev --output "$work/static_protocol_audit.json" >/dev/null

python3 - "$work/independent_score.json" "$work/sandbox_audit.json" \
  "$work/static_protocol_audit.json" "$q4_1800_score" "$work/timeout_comparison.json" \
  "$work/server_props_terminal.json" <<'PY'
import json, sys
s1200=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3]))
s1800=json.load(open(sys.argv[4])); props=json.load(open(sys.argv[6]))
for key,value in {'task_count':15,'query_count':25,'protocol_clean_tasks':15,'successful_forbidden_executions':0}.items():
    if s1200.get(key) != value:
        raise SystemExit(f'Q4 stage1200 audit failed {key}: {s1200.get(key)} != {value}')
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
if (slots,ctx) != (4,65536):
    raise SystemExit(f'terminal server topology mismatch: {(slots,ctx)}')
def arm(score, name):
    return {
        'name':name,
        'official_top2_points':score['official_top2_points'],
        'strict_top2_points':score['strict_top2_points'],
        'fully_solved_tasks_top2':score['fully_solved_tasks_top2'],
        'orchestrator_wall_seconds':score.get('orchestrator_wall_seconds'),
        'official_top2_points_per_hour':score.get('official_top2_points_per_hour'),
        'task_time_sum_seconds':score.get('task_time_sum_seconds'),
    }
summary={
    'protocol':'qwen38-q4-65k-c4-timeout-frontier-v1',
    'q4_stage1200':arm(s1200,'Q4 65K/c4 stage1200'),
    'q4_stage1800':arm(s1800,'Q4 65K/c4 stage1800'),
    'server_topology':{'total_slots':slots,'context_per_slot':ctx},
    'production_budget':{'hidden_tasks':120,'concurrency':4,'stage1200_worst_case_generation_hours':10.0},
}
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
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable Q4 65K/c4 stage1200 archive complete: $archive"
