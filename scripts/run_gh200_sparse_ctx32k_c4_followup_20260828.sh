#!/usr/bin/env bash
set -euo pipefail

profile=${1:?usage: run_gh200_sparse_ctx32k_c4_followup_20260828.sh A|B}
repo=/home/ubuntu/arc2026
image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
image_digest=vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
empty_nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
orchestrator=$repo/scripts/orchestrate_opencode_experiment_queue.py
sandbox_auditor=$repo/scripts/audit_opencode_sandbox_run_20260828.py
rescorer=$repo/scripts/independent_rescore_opencode_records_20260828.py
opencode_bin=/home/ubuntu/.opencode/bin/opencode
runtime_tool=$repo/src/modules/arc_tools.py
first15=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

case "$profile" in
  A)
    host_label=gh200a
    predecessor=arc-gh200a-post-airv8-qwen3coder-screen-recovery-20260828.service
    model_repo=Qwen/Qwen3-Coder-30B-A3B-Instruct
    model_revision=b2cff646eb4bb1d68355c01b18ae02e7cf42d120
    model_path=/lambda/nfs/east-3/arc2026-drm/models/Qwen3-Coder-30B-A3B-Instruct-b2cff646
    model_id=qwen3-coder-30b-a3b-inductive
    model_label=qwen3_coder_30b_a3b
    prior_root=$repo/eval_out/qwen3_coder_30b_a3b_nothink_codeonly_ctx16k_c8_holdout15_gh200a_20260828
    prior_container=arc-qwen3-coder-30b-a3b-inductive-20260828
    old_container=qwen38-opencode-precommit-fixed-c30
    ;;
  B)
    host_label=gh200b
    predecessor=arc-gh200b-post-airv8-qwen36-screen-20260828.service
    model_repo=Qwen/Qwen3.6-35B-A3B
    model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0
    model_path=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.6-35B-A3B-995ad96e
    model_id=qwen36-35b-a3b-inductive
    model_label=qwen36_35b_a3b
    prior_root=$repo/eval_out/qwen36_35b_a3b_nothink_codeonly_ctx16k_c8_holdout15_gh200b_20260828
    prior_container=arc-qwen36-35b-a3b-inductive-20260828
    old_container=qwen38-nvfp4-opencode-taskgroup-c30
    ;;
  *)
    echo "profile must be A or B" >&2
    exit 2
    ;;
esac

new_container=${prior_container%-20260828}-ctx32k-c4-20260828
run_root=$repo/eval_out/${model_label}_nothink_codeonly_ctx32k_c4_holdout15_${host_label}_20260828
experiment=${model_label}_nothink_codeonly_ctx32k_holdout15
plan=$repo/eval_out/${model_label}_nothink_codeonly_ctx32k_c4_holdout15_${host_label}_plan_20260828.json
state=$run_root/orchestrator.state.json
log=$run_root/transition.log
server_log=$run_root/server.log

mkdir -p "$run_root"
exec > >(tee -a "$log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

restore_qwen38() {
  set +e
  say "restoring preserved Qwen3.8 container $old_container"
  docker stop --time 30 "$new_container" >/dev/null 2>&1 || true
  docker rm -f "$new_container" >/dev/null 2>&1 || true
  docker start "$old_container" >/dev/null 2>&1 || true
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      current=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models 2>/dev/null | \
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
      if [[ "$current" == qwen38-nvfp4 ]]; then
        say "preserved Qwen3.8 server is healthy"
        return 0
      fi
    fi
    sleep 5
  done
  say "ERROR: preserved Qwen3.8 server did not recover" >&2
  return 1
}

swapped=0
on_error() {
  rc=$?
  trap - ERR
  say "32K/c4 sparse follow-up failed with rc=$rc"
  if [[ "$swapped" == 1 ]]; then
    restore_qwen38 || true
  fi
  exit "$rc"
}
trap on_error ERR

say "waiting for exact 16K/c8 predecessor $predecessor"
while true; do
  active_state=$(systemctl show "$predecessor" --property=ActiveState --value)
  case "$active_state" in
    active|activating|deactivating) sleep 15 ;;
    inactive|failed) break ;;
    *) say "unexpected predecessor state $active_state" >&2; exit 1 ;;
  esac
done
[[ "$(systemctl show "$predecessor" --property=Result --value)" == success ]]
[[ -s "$prior_root/summary.json" ]]

python3 - "$prior_root/summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
if summary.get("tasks") != 15 or summary.get("queries") != 25:
    raise SystemExit("16K/c8 predecessor coverage mismatch")
if summary.get("protocol_audit_ok") is not True:
    raise SystemExit("16K/c8 predecessor protocol audit did not pass")
if float(summary.get("official_top1_points") or 0) != 0:
    raise SystemExit("16K/c8 predecessor produced score; automatic context recovery is not justified")
if int(summary.get("error_queries") or 0) < 20:
    raise SystemExit("16K/c8 predecessor was not dominated by context/tool failures")
print("16K/c8 predecessor is a zero-score, error-dominated context failure; 32K/c4 recovery admitted")
PY

[[ ! -e "$plan" && ! -e "$state" && ! -e "$run_root/$experiment" ]]
[[ "$(sha256sum "$empty_nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ "$(sha256sum "$orchestrator" | awk '{print $1}')" == 82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4 ]]
[[ -x "$opencode_bin" && -x /usr/bin/bwrap ]]

if pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' | \
  grep -v -F "$0" | grep -q .; then
  say "an evaluator is unexpectedly active; refusing model restart" >&2
  pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' || true
  exit 1
fi

current=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$current" == "$model_id" ]]
docker inspect "$prior_container" >"$run_root/prior_sparse_container.inspect.json"
docker image inspect "$image" >"$run_root/vllm_image.inspect.json"

say "restarting only the sparse candidate at 32K/c4"
docker stop --time 60 "$prior_container" >/dev/null
swapped=1
docker rm -f "$new_container" >/dev/null 2>&1 || true
docker run -d \
  --name "$new_container" \
  --gpus all \
  --ipc host \
  --network host \
  -v "$model_path:/models/candidate:ro" \
  "$image" \
  --model /models/candidate \
  --served-model-name "$model_id" \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 32768 \
  --gpu-memory-utilization 0.94 \
  --no-enable-prefix-caching \
  --async-scheduling \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking":false}' >/dev/null

ready=0
for _ in $(seq 1 360); do
  if ! docker inspect "$new_container" --format '{{.State.Running}}' 2>/dev/null | grep -qx true; then
    docker logs "$new_container" >"$server_log" 2>&1 || true
    say "32K/c4 candidate exited during startup" >&2
    exit 1
  fi
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    current=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    if [[ "$current" == "$model_id" ]]; then ready=1; break; fi
  fi
  sleep 5
done
[[ "$ready" == 1 ]]
docker logs "$new_container" >"$server_log" 2>&1 || true
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader >"$run_root/server_gpu_ready.csv"

python3 - "$plan" "$experiment" "$model_id" "$first15" <<'PY'
import json, pathlib, sys
path, experiment, model_id, task_csv = sys.argv[1:]
argv = [
    "/usr/bin/python3", "-u", "scripts/run_nvarc_opencode_fallback.py",
    "--challenges", "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json",
    "--nvarc-submission", "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json",
    "--base-url", "http://127.0.0.1:8000",
    "--model-id", model_id,
    "--opencode-variant", "low",
    "--context-size", "32768",
    "--output-limit", "8192",
    "--stage-timeout", "3600",
    "--precommit-timeout", "1",
    "--recovery-timeout", "1",
    "--final-candidate-timeout", "1",
    "--reconcile-output-limit", "4096",
    "--reconcile-timeout", "1",
    "--precommit-reasoning-budget", "0",
    "--no-precommit-format-repair",
    "--precommit-output-limit", "4096",
    "--direct-output-limit", "4096",
    "--direct-candidate-output-limit", "4096",
    "--final-candidate-reasoning-budget", "0",
    "--airv-mode", "single",
    "--single-code-only",
    "--solver-tool-first",
    "--opencode-bin", "/home/ubuntu/.opencode/bin/opencode",
    "--bwrap-bin", "/usr/bin/bwrap",
    "--opencode-sandbox",
    "--sandbox-network-mode", "isolated",
]
plan = {
    "format_version": 1,
    "target_concurrency": 4,
    "experiments": [{"name": experiment, "task_ids": task_csv.split(","), "argv": argv}],
}
pathlib.Path(path).write_text(json.dumps(plan, indent=2) + "\n")
PY
sha256sum "$plan" >"$run_root/plan.SHA256"
chown -R ubuntu:ubuntu "$run_root"

say "launching matched holdout15 at 32K/c4"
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
    raise SystemExit(f"32K/c4 sparse screen did not naturally complete: {statuses}")
print("32K/c4 sparse screen naturally complete: 15/15")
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

python3 - "$run_root/independent_protocol_audit.json" "$run_root/independent_score.json" "$run_root/summary.json" "$model_repo" "$model_revision" "$image_digest" <<'PY'
import json, pathlib, sys
audit_path, score_path, output_path, model_repo, revision, image_digest = sys.argv[1:]
audit = json.load(open(audit_path))
score = json.load(open(score_path))
if audit.get("clean") is not True or audit.get("task_count") != 15 or audit.get("record_count") != 25:
    raise SystemExit("32K/c4 protocol audit failed or has incomplete coverage")
if score.get("task_count") != 15 or score.get("query_count") != 25:
    raise SystemExit("32K/c4 score coverage mismatch")
wall = float(score.get("orchestrator_wall_seconds") or 0)
exact1 = int(score.get("fully_solved_tasks_top1") or 0)
exact2 = int(score.get("fully_solved_tasks_top2") or 0)
summary = {
    "format_version": 1,
    "model_repo": model_repo,
    "model_revision": revision,
    "vllm_image_digest": image_digest,
    "protocol": "nothink_codeonly_ctx32k_c4_single_strict_sandbox",
    "tasks": score["task_count"],
    "queries": score["query_count"],
    "wall_seconds": wall,
    "exact_tasks_top1": exact1,
    "exact_tasks_top2": exact2,
    "exact_tasks_top1_per_hour": exact1 * 3600 / wall if wall else 0.0,
    "exact_tasks_top2_per_hour": exact2 * 3600 / wall if wall else 0.0,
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

docker logs "$new_container" >"$server_log" 2>&1 || true
(
  cd "$run_root"
  sums_tmp=$(mktemp /tmp/arc-sparse-ctx32-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS ! -name transition.log -print0 | \
    sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
say "32K/c4 sparse recovery is terminal, audited, and archived in place; candidate remains loaded"
trap - ERR
