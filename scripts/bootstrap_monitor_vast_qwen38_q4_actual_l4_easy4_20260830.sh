#!/usr/bin/env bash
set -Eeuo pipefail

controller_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
instance_id=${VAST_INSTANCE_ID:?VAST_INSTANCE_ID is required}
expected_label=${VAST_EXPECTED_LABEL:?VAST_EXPECTED_LABEL is required}
remote_host=${VAST_REMOTE_HOST:?VAST_REMOTE_HOST is required}
remote_port=${VAST_REMOTE_PORT:?VAST_REMOTE_PORT is required}
remote_key=${VAST_REMOTE_KEY:-/home/jcole75/.ssh/vast_ai_ed25519}
repo=/home/jcole75/arc2026
llama_source_archive=/media/jcole75/8T/arc2026-runs/source-cache/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz
llama_source_sha=e26beb2d3e45ea6fc3d611fa98b69159e1c3ca15473197375bd2af8b1cd281c1
llama_source_bytes=36871166
remote_repo=/workspace/arc2026
remote_bundle=/workspace/qwen38-q4-actual-l4-easy4-bundle-20260830
remote_root=/workspace/qwen38-q4-actual-l4-easy4-result-20260830
archive=${VAST_ARCHIVE:-/media/jcole75/8T/arc2026-runs/vast-qwen38-q4-actual-l4-easy4-${instance_id}-20260830}
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-vast-qwen38-q4-actual-l4-easy4-20260830.html
bootstrap_log=${VAST_BOOTSTRAP_LOG:-${archive}.bootstrap.log}
tasks=16b78196,16de56c4,36a08778,4a21e3da
destroyed=false

mkdir -p "$archive" "$dashboard_dir"
exec > >(tee -a "$bootstrap_log") 2>&1

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i "$remote_key" -p "$remote_port" "$remote_host")
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"

destroy_instance() {
  [[ "$destroyed" == false ]] || return 0
  set +e
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" --expected-label "$expected_label" --env-file "$repo/.env"
  local rc=$?
  set -e
  [[ "$rc" -eq 0 ]] && destroyed=true
  return "$rc"
}

sync_archive() {
  set +e
  rsync -a --partial -e "$rsync_shell" "$remote_host:$remote_root/" "$archive/"
  set -e
}

render_dashboard() {
  [[ -s "$archive/records.json" && -s "$archive/submission.json" ]] || return 0
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" --host local \
    --records "$archive/records.json" --final "$archive/submission.json" \
    --scratch-root "$archive/scratch" \
    --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
    --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
    --task-ids "$tasks" --output "$dashboard" \
    --settings-json "$repo/eval_out/vast_qwen38_q4_actual_l4_easy4_dashboard_settings_20260830.json" --once || true
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM ERR
  set +e
  sync_archive
  render_dashboard
  destroy_instance
  exit "$rc"
}
trap on_exit EXIT INT TERM ERR

/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" --expected-label "$expected_label" --env-file "$repo/.env" --dry-run

say "waiting for SSH on exact label-checked one-L4 rental"
for _ in $(seq 1 180); do
  if ssh "${ssh_args[@]}" true >/dev/null 2>&1; then break; fi
  sleep 10
done
ssh "${ssh_args[@]}" true
ssh "${ssh_args[@]}" 'nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader; df -h /workspace'

stage=$(mktemp -d /tmp/vast-q4-actual-l4-easy4-stage.XXXXXX)
trap 'rm -rf -- "$stage"' RETURN
mkdir -p "$stage/scripts" "$stage/src/modules" "$stage/docs/experiments" \
  "$stage/dist/kaggle-datasets/arc2-holdout30-drm-test" "$stage/eval_out"
for file in run_vast_qwen38_q4_actual_l4_easy4_20260830.sh run_nvarc_opencode_fallback.py \
  eval_opencode_precommit_reconcile_arc2.py arc_eval_parse.py; do
  source_file="$repo/scripts/$file"
  if [[ "$file" == run_vast_qwen38_q4_actual_l4_easy4_20260830.sh ]]; then
    source_file="$controller_dir/$file"
  fi
  cp "$source_file" "$stage/scripts/"
done
for file in arc_tools.py opencode_arc_runner.py nvarc_opencode_ensemble.py; do
  cp "$repo/src/modules/$file" "$stage/src/modules/"
done
cp "$repo/docs/experiments/qwen38_q4_actual_l4_single_easy4_plan_20260830.json" \
  "$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_panel_20260830.json" "$stage/docs/experiments/"
cp "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  "$stage/dist/kaggle-datasets/arc2-holdout30-drm-test/"
cp "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" "$stage/eval_out/"
cp /home/jcole75/.opencode/bin/opencode "$stage/opencode"
[[ "$(stat -c %s "$llama_source_archive")" == "$llama_source_bytes" ]]
[[ "$(sha256sum "$llama_source_archive" | awk '{print $1}')" == "$llama_source_sha" ]]
cp "$llama_source_archive" "$stage/"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
ssh "${ssh_args[@]}" "test ! -e '$remote_bundle' && test ! -e '$remote_root'; mkdir -p '$remote_bundle' '$remote_repo'"
rsync -a --checksum -e "$rsync_shell" "$stage/" "$remote_host:$remote_bundle/"
ssh "${ssh_args[@]}" "
  set -Eeuo pipefail
  cd '$remote_bundle'
  sha256sum -c --quiet SHA256SUMS
  cp -a '$remote_bundle/.' '$remote_repo/'
  cd '$remote_repo'
  sha256sum -c --quiet SHA256SUMS
"
rm -rf -- "$stage"
trap - RETURN

say "starting detached actual-L4 Q4 one-replica easy4 gate"
ssh "${ssh_args[@]}" "nohup setsid env VAST_GATE_BUNDLE='$remote_bundle' VAST_GATE_REPO='$remote_repo' VAST_GATE_ROOT='$remote_root' /bin/bash '$remote_bundle/scripts/run_vast_qwen38_q4_actual_l4_easy4_20260830.sh' >'$remote_bundle/nohup.log' 2>&1 </dev/null & echo \$! >'$remote_bundle/run.pid'"
sleep 2
ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid')"

while true; do
  sync_archive
  render_dashboard
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then break; fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid') 2>/dev/null"; then
    say "remote gate exited without terminal marker"
    exit 30
  fi
  sleep 30
done

sync_archive
remote_rc=$(cat "$archive/TERMINAL.rc")
if [[ "$remote_rc" == 0 ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
else
  (cd "$archive" && sha256sum -c --quiet PARTIAL_SHA256SUMS)
  say "remote gate failed rc=$remote_rc; partial manifest verified"
  exit "$remote_rc"
fi
records=$archive/final.records.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
panel=$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_panel_20260830.json
"$repo/.venv/bin/python" "$repo/scripts/independent_rescore_opencode_records.py" \
  --records "$records" --solutions "$solutions" --output "$archive/independent_score.json"
set +e
"$repo/.venv/bin/python" "$repo/scripts/audit_opencode_sandbox_run.py" \
  --records "$records" --challenges "$challenges" --scratch-root "$archive/scratch" \
  --runtime-tool "$repo/src/modules/arc_tools.py" --output "$archive/sandbox_audit.json"
sandbox_rc=$?
"$repo/.venv/bin/python" "$repo/scripts/audit_arc2_skill_v2_code.py" \
  --records "$records" --challenges "$challenges" --panel-manifest "$panel" --panel dev \
  --output "$archive/static_protocol_audit.json"
static_rc=$?
set -e
printf '%s\n' "$sandbox_rc" >"$archive/sandbox_audit_exit.txt"
printf '%s\n' "$static_rc" >"$archive/static_protocol_audit_exit.txt"

python3 - "$archive" "$sandbox_rc" "$static_rc" <<'PY'
import json, re, sys
from pathlib import Path
root=Path(sys.argv[1])
sandbox_rc=int(sys.argv[2])
static_rc=int(sys.argv[3])
score=json.loads((root/"independent_score.json").read_text())
records=json.loads((root/"final.records.json").read_text()).get("records") or []
metrics=(root/"server.metrics.terminal.txt").read_text()
execution_mode=(root/"EXECUTION_MODE.txt").read_text().strip()
label_safety=json.loads((root/"label_safety.json").read_text())
def metric(name):
    vals=[float(x) for x in re.findall(r"^"+re.escape(name)+r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)$",metrics,re.M)]
    if not vals: raise SystemExit("missing metric "+name)
    return sum(vals)
tok=metric("llamacpp:tokens_predicted_total")
sec=metric("llamacpp:tokens_predicted_seconds_total")
rate=tok/sec if sec else 0.0
stub='raise NotImplementedError("implement transform(grid)")'
stub_count=sum(stub in str(r.get("solver_source_final") or "") for r in records)
stub_rate=stub_count/len(records) if records else 1.0
wall=float(score.get("orchestrator_wall_seconds") or 0.0)
label_tree_clean=int(label_safety.get("solution_file_count",-1))==0
sandbox_clean=(
  execution_mode in {"bubblewrap_isolated","landlock_label_safe"}
  and sandbox_rc==0
)
gates={
  "official_top2_at_least_1": float(score.get("official_top2_points") or 0)>=1.0,
  "exact_tasks_at_least_1": int(score.get("fully_solved_tasks_top2") or 0)>=1,
  "stub_rate_below_half": stub_rate<0.5,
  "generation_tok_s_at_least_15": rate>=15.0,
  "wall_at_most_7800": wall<=7800,
  "protocol_clean": int(score.get("protocol_clean_tasks") or 0)==4 and static_rc==0 and sandbox_clean and label_tree_clean,
}
payload={
  "status":"promote" if all(gates.values()) else "reject",
  "official_top1_points":score.get("official_top1_points"),
  "official_top2_points":score.get("official_top2_points"),
  "fully_solved_tasks_top2":score.get("fully_solved_tasks_top2"),
  "query_hits_top2":score.get("query_top2"),
  "error_queries":score.get("error_queries"),
  "wall_seconds":wall,
  "generation_tokens":tok,
  "generation_seconds":sec,
  "generation_tokens_per_second":rate,
  "stub_solver_records":stub_count,
  "stub_solver_rate":stub_rate,
  "execution_mode":execution_mode,
  "label_safety":label_safety,
  "sandbox_audit_exit":sandbox_rc,
  "static_protocol_audit_exit":static_rc,
  "gates":gates,
}
(root/"comparison.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,sort_keys=True))
PY

render_dashboard
cp "$dashboard" "${dashboard%.html}.json" "$archive/"
cp "$repo/docs/experiments/qwen38_q4_actual_l4_single_easy4_plan_20260830.json" \
  "$repo/eval_out/vast_qwen38_q4_actual_l4_easy4_dashboard_settings_20260830.json" \
  "$repo/scripts/run_vast_qwen38_q4_actual_l4_easy4_20260830.sh" \
  "$repo/scripts/bootstrap_monitor_vast_qwen38_q4_actual_l4_easy4_20260830.sh" "$archive/"
touch "$archive/AUDIT_COMPLETE"
(cd "$archive" && find . -type f ! -name LOCAL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >LOCAL_SHA256SUMS)
(cd "$archive" && sha256sum -c --quiet LOCAL_SHA256SUMS)
chmod -R a-w "$archive"
say "actual-L4 easy4 gate audited and archived; destroying rental early"
destroy_instance
trap - EXIT INT TERM ERR
