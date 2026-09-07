#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_q8kv_65k_4replica_easy4_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_4replica_easy4_gh200a_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200a-qwen38-q4-replica-easy4-20260830.html
plan=$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_plan_20260830.json
panel=$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_panel_20260830.json
dashboard_settings=$repo/eval_out/qwen38_q4_replica_easy4_gh200a_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
container=qwen38-opencode-precommit-fixed-c30
dashboard_unit=arc-dashboard-gh200a-qwen38-q4-replica-easy4-20260830.service
tasks=16b78196,16de56c4,36a08778,4a21e3da
stub='raise NotImplementedError("implement transform(grid)")'

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  say 'stopping only the four Q4 replicas and restoring preserved A vLLM container'
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop arc-gh200a-qwen38-q4-easy4-l4replica-{1,2,3,4}-20260830.service 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  for _ in $(seq 1 120); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"; then
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
        "test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4"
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
[[ ! -e "$archive" && -s "$plan" && -s "$panel" && -s "$dashboard_settings" ]]
say 'waiting for GH200A Q4 replica easy4 generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-q4-replica-easy4-finalize.XXXXXX)
stage=
audit_ok=false
cleanup() {
  if [[ "$audit_ok" != true ]]; then restore_vllm || true; fi
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/server_props_terminal" "$work/server_journals"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
for port in 8001 8002 8003 8004; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:$port/props" >"$work/server_props_terminal/$port.json"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 10 http://127.0.0.1:$port/metrics" >"$work/server_props_terminal/$port.metrics.txt"
  idx=$((port-8000))
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo journalctl -u arc-gh200a-qwen38-q4-easy4-l4replica-${idx}-20260830.service --no-pager" \
    >"$work/server_journals/$port.log"
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "nvidia-smi -q" >"$work/nvidia_smi_terminal.txt"
cp --reflink=auto "$plan" "$panel" "$dashboard_settings" \
  scripts/launch_gh200a_qwen38_q4_replica_easy4_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_q4_replica_easy4_20260830.sh \
  scripts/finalize_gh200a_qwen38_q4_replica_easy4_20260830.sh \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" --output "$work/independent_score.json"
set +e
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --scratch-root "$work/run/scratch" --runtime-tool "$runtime_tool" --output "$work/sandbox_audit.json"
sandbox_rc=$?
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" --challenges "$challenges" \
  --panel-manifest "$panel" --panel dev --output "$work/static_protocol_audit.json" >/dev/null
static_rc=$?
set -e
printf '%s\n' "$sandbox_rc" >"$work/sandbox_audit_exit.txt"
printf '%s\n' "$static_rc" >"$work/static_protocol_audit_exit.txt"
python3 - "$work/independent_score.json" "$work/sandbox_audit.json" "$work/static_protocol_audit.json" \
  "$sandbox_rc" "$static_rc" "$work/server_props_terminal" "$work/run/BUILD_RECEIPT.json" \
  "$work/run/final.records.json" "$work/comparison.json" "$stub" <<'PY'
import json,pathlib,sys
score=json.load(open(sys.argv[1])); sandbox=json.load(open(sys.argv[2])); static=json.load(open(sys.argv[3]))
sandbox_rc=int(sys.argv[4]); static_rc=int(sys.argv[5]); props_dir=pathlib.Path(sys.argv[6]); receipt=json.load(open(sys.argv[7]))
records=json.load(open(sys.argv[8])); out=pathlib.Path(sys.argv[9]); stub=sys.argv[10]
for key,value in {"task_count":4,"query_count":7,"protocol_clean_tasks":4,"successful_forbidden_executions":0}.items():
    if score.get(key)!=value: raise SystemExit(f"terminal score mismatch {key}: {score.get(key)} != {value}")
if sandbox_rc or static_rc or not sandbox.get("clean") or not static.get("clean"):
    raise SystemExit("sandbox/static audit failed")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count")!=0:
    raise SystemExit("successful forbidden execution")
for port in (8001,8002,8003,8004):
    p=json.load(open(props_dir/f'{port}.json'))
    slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
    ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
    if (slots,ctx)!=(1,65536): raise SystemExit(f"terminal topology mismatch on {port}: {(slots,ctx)}")
if receipt.get('source_commit')!='fe8156f789011f6ea0baf6917ea09f88b89d9554' or not receipt.get('ggml_cuda_fa_all_quants'):
    raise SystemExit('build receipt mismatch')
rows=records.get('records') or []
stub_count=sum(stub in str(row.get('solver_source_final') or '') for row in rows)
stub_rate=(stub_count/len(rows)) if rows else 1.0
promote=(
    int(score.get('fully_solved_tasks_top2') or 0)>=1
    and stub_rate<0.5
)
payload={
    "protocol":"qwen38-q4-q8kv-65k-4replica-easy4-comparison-v1",
    "status": "promote" if promote else "do_not_promote",
    "official_top2_points": score["official_top2_points"],
    "strict_top2_points": score["strict_top2_points"],
    "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
    "error_queries": score.get("error_queries"),
    "orchestrator_wall_seconds": score["orchestrator_wall_seconds"],
    "record_count": len(rows),
    "stub_solver_records": stub_count,
    "stub_solver_rate": stub_rate,
    "gates": {
        "at_least_one_exact_task": int(score.get('fully_solved_tasks_top2') or 0)>=1,
        "stub_rate_below_half": stub_rate<0.5,
        "protocol_and_sandbox_clean": True,
    },
}
out.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n")
print(json.dumps(payload, sort_keys=True))
PY

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py --host local \
  --records "$work/run/final.records.json" --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" --challenges "$challenges" --solutions "$solutions" \
  --task-ids "$tasks" --output "$dashboard" --settings-json "$dashboard_settings" --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true
restore_vllm
audit_ok=true
if [[ -d "$work/run/scratch" ]]; then tar -C "$work/run" -czf "$work/run/scratch.tar.gz" scratch; rm -rf -- "$work/run/scratch"; fi
touch "$work/AUDIT_COMPLETE"
manifest=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable Q4 replica easy4 archive complete: $archive"
