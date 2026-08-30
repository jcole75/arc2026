#!/usr/bin/env bash
set -euo pipefail

profile=${1:?usage: transition_gh200_airv8_to_sparse_inductive_screen_20260828.sh A|B}
repo=/home/ubuntu/arc2026
image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
image_digest=vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
empty_nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
orchestrator=$repo/scripts/orchestrate_opencode_experiment_queue.py
airv_auditor=$repo/scripts/audit_airv_result.py
sandbox_auditor=$repo/scripts/audit_opencode_sandbox_run_20260828.py
rescorer=$repo/scripts/independent_rescore_opencode_records_20260828.py
opencode_bin=/home/ubuntu/.opencode/bin/opencode
runtime_tool=$repo/src/modules/arc_tools.py
first15=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
views=identity,rot90,rot180,rot270,hmirror,vmirror,dmirror,cmirror
airv_expected_task_ids=$first15
airv_audit_scratch=

case "$profile" in
  A)
    host_label=gh200a
    airv_unit=arc-gh200a-low-airv8-after-second15-20260828.service
    airv_root=$repo/eval_out/qwen38_27b_nvfp4_low_directcode_airv8_consensus6_holdout15_hostA_20260828
    old_container=qwen38-opencode-precommit-fixed-c30
    model_repo=Qwen/Qwen3-Coder-30B-A3B-Instruct
    model_revision=b2cff646eb4bb1d68355c01b18ae02e7cf42d120
    model_path=/lambda/nfs/east-3/arc2026-drm/models/Qwen3-Coder-30B-A3B-Instruct-b2cff646
    model_id=qwen3-coder-30b-a3b-inductive
    model_label=qwen3_coder_30b_a3b
    new_container=arc-qwen3-coder-30b-a3b-inductive-20260828
    ;;
  B)
    host_label=gh200b
    airv_unit=arc-gh200b-medium-airv8-after-second15-20260828.service
    airv_root=$repo/eval_out/qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
    old_container=qwen38-nvfp4-opencode-taskgroup-c30
    model_repo=Qwen/Qwen3.6-35B-A3B
    model_revision=995ad96eacd98c81ed38be0c5b274b04031597b0
    model_path=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.6-35B-A3B-995ad96e
    model_id=qwen36-35b-a3b-inductive
    model_label=qwen36_35b_a3b
    new_container=arc-qwen36-35b-a3b-inductive-20260828
    ;;
  *)
    echo "profile must be A or B" >&2
    exit 2
    ;;
esac

airv_stop_receipt=$airv_root/registered_stop_receipt.json
airv_audit_scratch=$airv_root/scratch
if [[ -s "$airv_stop_receipt" ]]; then
  airv_expected_task_ids=$(python3 - "$airv_stop_receipt" "$first15" <<'PY'
import json, sys
path, allowed_csv = sys.argv[1:]
d = json.load(open(path))
allowed = set(allowed_csv.split(","))
tasks = d.get("completed_task_ids") or []
if d.get("format_version") != 1 or d.get("gate_crossed") is not True:
    raise SystemExit("invalid AIRV registered-stop receipt")
if len(tasks) < 8 or len(tasks) != len(set(tasks)) or not set(tasks).issubset(allowed):
    raise SystemExit("invalid completed-task cohort in AIRV stop receipt")
if float(d.get("reference_top1_points") or 0) < 2:
    raise SystemExit("AIRV stop receipt has insufficient reference points")
if float(d.get("historical_ease_ratio") or 0) < 0.8:
    raise SystemExit("AIRV stop receipt has insufficient historical ease")
if float(d.get("top1_ratio") if d.get("top1_ratio") is not None else 1) >= 0.5:
    raise SystemExit("AIRV top1 stop ratio was not strictly below 0.5")
if float(d.get("top2_ratio") if d.get("top2_ratio") is not None else 1) >= 0.5:
    raise SystemExit("AIRV top2 stop ratio was not strictly below 0.5")
print(",".join(tasks))
PY
  )
  airv_audit_scratch=$airv_root/registered_stop_scratch_subset
  [[ -d "$airv_audit_scratch" ]]
  echo "[$(date -u +%FT%TZ)] using registered AIRV stop cohort $airv_expected_task_ids"
fi

run_root=$repo/eval_out/${model_label}_nothink_codeonly_ctx16k_c8_holdout15_${host_label}_20260828
experiment=${model_label}_nothink_codeonly_ctx16k_holdout15
plan=$repo/eval_out/${model_label}_nothink_codeonly_ctx16k_c8_holdout15_${host_label}_plan_20260828.json
state=$run_root/orchestrator.state.json
log=$run_root/transition.log
container_log=$run_root/server.log
airv_audit=$run_root/prior_airv8_independent_audit.json

mkdir -p "$run_root"
exec > >(tee -a "$log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { echo "[$(timestamp)] $*"; }

restore_old_model() {
  set +e
  say "restoring preserved Qwen3.8 container $old_container"
  docker stop --time 30 "$new_container" >/dev/null 2>&1 || true
  docker rm -f "$new_container" >/dev/null 2>&1 || true
  docker start "$old_container" >/dev/null 2>&1 || true
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      current_model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models 2>/dev/null | \
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
      if [[ "$current_model" == qwen38-nvfp4 ]]; then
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
  say "sparse-screen transition failed with rc=$rc"
  if [[ "$swapped" == 1 ]]; then
    restore_old_model || true
  fi
  exit "$rc"
}
trap on_error ERR

say "waiting for exact predecessor unit $airv_unit"
while true; do
  active_state=$(systemctl show "$airv_unit" --property=ActiveState --value)
  case "$active_state" in
    active|activating|deactivating) sleep 20 ;;
    inactive|failed) break ;;
    *) say "unexpected predecessor unit state $active_state" >&2; exit 1 ;;
  esac
done
[[ "$(systemctl show "$airv_unit" --property=Result --value)" == success ]]
[[ -s "$airv_root/result.json" ]]

say "independently auditing terminal AIRV8 predecessor"
python3 "$airv_auditor" \
  --result "$airv_root/result.json" \
  --scratch-root "$airv_audit_scratch" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --expected-task-ids "$airv_expected_task_ids" \
  --expected-views "$views" \
  --expected-consensus-min-votes 6 \
  --require-filesystem-sandboxed \
  --fail-on-forbidden-access \
  --output "$airv_audit"
python3 - "$airv_audit" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1]))
if audit.get("ok") is not True:
    raise SystemExit("predecessor AIRV8 audit did not pass")
print(json.dumps({"airv8_scores": audit.get("scores"), "airv8_runtime": audit.get("runtime")}, sort_keys=True))
PY

say "validating pinned model snapshot"
python3 - "$model_path/SNAPSHOT_COMPLETE.json" "$model_repo" "$model_revision" "$model_path" <<'PY'
import json, pathlib, sys
marker_path, expected_repo, expected_revision, root_text = sys.argv[1:]
root = pathlib.Path(root_text)
marker = json.load(open(marker_path))
if marker.get("repo_id") != expected_repo or marker.get("revision") != expected_revision:
    raise SystemExit("model snapshot identity mismatch")
files = marker.get("files") or []
if len(files) != marker.get("file_count"):
    raise SystemExit("model snapshot file-count mismatch")
total = 0
for row in files:
    path = root / row["path"]
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        raise SystemExit(f"model snapshot file mismatch: {path}")
    total += row["bytes"]
if total != marker.get("total_bytes"):
    raise SystemExit("model snapshot byte-count mismatch")
print(f"verified {expected_repo}@{expected_revision}: {len(files)} files, {total} bytes")
PY

[[ "$(sha256sum "$empty_nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1 ]]
[[ "$(sha256sum "$orchestrator" | awk '{print $1}')" == 82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4 ]]
[[ -x "$opencode_bin" && -x /usr/bin/bwrap ]]

resume_prelaunch=0
if [[ -e "$plan" ]]; then
  # A failed handoff may leave only the frozen plan behind.  It is safe to
  # resume that exact prelaunch state, but never an evaluator that wrote state
  # or created its experiment directory.
  [[ ! -e "$state" ]]
  [[ ! -e "$run_root/$experiment" ]]
  python3 - "$plan" "$experiment" "$model_id" "$first15" <<'PY'
import json, sys
path, expected_experiment, expected_model, expected_tasks = sys.argv[1:]
plan = json.load(open(path))
experiments = plan.get("experiments") or []
if plan.get("format_version") != 1 or plan.get("target_concurrency") != 8 or len(experiments) != 1:
    raise SystemExit("prelaunch recovery plan envelope mismatch")
experiment = experiments[0]
if experiment.get("name") != expected_experiment:
    raise SystemExit("prelaunch recovery experiment mismatch")
if experiment.get("task_ids") != expected_tasks.split(","):
    raise SystemExit("prelaunch recovery task cohort mismatch")
argv = experiment.get("argv") or []
for expected in ("--model-id", expected_model, "--context-size", "16384", "--single-code-only", "--opencode-sandbox"):
    if expected not in argv:
        raise SystemExit(f"prelaunch recovery plan is missing {expected!r}")
print("validated exact prelaunch recovery plan")
PY
  resume_prelaunch=1
  say "recovering exact frozen plan left before evaluator launch"
else
  [[ ! -e "$run_root/$experiment" ]]
fi

if pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' | \
  grep -v -F "$airv_unit" | grep -v -F "$0" | grep -q .; then
  say "an OpenCode orchestrator/child is unexpectedly still active; refusing model swap" >&2
  pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' || true
  exit 1
fi

current_model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$current_model" == qwen38-nvfp4 ]]
docker inspect "$old_container" >"$run_root/preserved_qwen38_container.inspect.json"
docker image inspect "$image" >"$run_root/vllm_image.inspect.json"

say "stopping only preserved Qwen3.8 container $old_container"
docker stop --time 60 "$old_container" >/dev/null
swapped=1
docker rm -f "$new_container" >/dev/null 2>&1 || true
say "starting $model_repo at 16K/c8 with thinking, prefix caching, and speculative decoding disabled"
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
  --max-model-len 16384 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 16384 \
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
    docker logs "$new_container" >"$container_log" 2>&1 || true
    say "candidate model container exited during startup" >&2
    exit 1
  fi
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    current_model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
      python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    if [[ "$current_model" == "$model_id" ]]; then
      ready=1
      break
    fi
  fi
  sleep 5
done
[[ "$ready" == 1 ]]
docker logs "$new_container" >"$container_log" 2>&1 || true
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader >"$run_root/server_gpu_ready.csv"

say "probing non-thinking chat response before ARC admission"
python3 - "$model_id" "$run_root/server_probe.json" <<'PY'
import json, sys, urllib.request
model, output = sys.argv[1:]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with exactly READY and nothing else."}],
    "max_tokens": 16,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    result = json.load(response)
message = result["choices"][0]["message"]
content = str(message.get("content") or "").strip()
if "READY" not in content:
    raise SystemExit(f"candidate model probe failed: {content!r}")
json.dump({"request": payload, "response": result}, open(output, "w"), indent=2, sort_keys=True)
print(f"candidate model probe passed: {content!r}")
PY

if [[ "$resume_prelaunch" == 0 ]]; then
python3 - "$plan" "$experiment" "$model_id" "$first15" <<'PY'
import json, pathlib, sys
path, experiment, model_id, task_csv = sys.argv[1:]
tasks = task_csv.split(",")
argv = [
    "/usr/bin/python3", "-u", "scripts/run_nvarc_opencode_fallback.py",
    "--challenges", "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json",
    "--nvarc-submission", "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json",
    "--base-url", "http://127.0.0.1:8000",
    "--model-id", model_id,
    "--opencode-variant", "low",
    "--context-size", "16384",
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
    "target_concurrency": 8,
    "experiments": [{"name": experiment, "task_ids": tasks, "argv": argv}],
}
pathlib.Path(path).write_text(json.dumps(plan, indent=2) + "\n")
PY
fi
sha256sum "$plan" >"$run_root/plan.SHA256"

# The transition runs as root because it owns the Docker model swap, while the
# label-safe evaluator runs as ubuntu.  Hand off the run root before runuser so
# atomic PID/state writes cannot fail on root-owned directories.
chown -R ubuntu:ubuntu "$run_root"

say "launching matched 15-task strict code-only screen"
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
    raise SystemExit(f"sparse screen did not naturally complete: {statuses}")
print("sparse screen naturally complete: 15/15")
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
if audit.get("clean") is not True:
    raise SystemExit("terminal protocol audit failed")
workspace = audit.get("workspace_audit") or {}
if audit.get("task_count") != 15 or audit.get("record_count") != 25:
    raise SystemExit("terminal protocol-audit coverage mismatch")
if workspace.get("checked_workspace_count") != 15:
    raise SystemExit("terminal workspace-audit coverage mismatch")
if score.get("task_count") != 15 or score.get("query_count") != 25:
    raise SystemExit("terminal score coverage mismatch")
wall = float(score.get("orchestrator_wall_seconds") or 0)
exact1 = int(score.get("fully_solved_tasks_top1") or 0)
exact2 = int(score.get("fully_solved_tasks_top2") or 0)
summary = {
    "format_version": 1,
    "model_repo": model_repo,
    "model_revision": revision,
    "vllm_image_digest": image_digest,
    "protocol": "nothink_codeonly_ctx16k_c8_single_strict_sandbox",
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

docker logs "$new_container" >"$container_log" 2>&1 || true
(
  cd "$run_root"
  sums_tmp=$(mktemp /tmp/arc-sparse-screen-sums.XXXXXX)
  find . -type f ! -name SHA256SUMS ! -name transition.log -print0 | \
    sort -z | xargs -0 sha256sum >"$sums_tmp"
  mv "$sums_tmp" SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)
say "sparse inductive screen is terminal, audited, and archived in place; candidate server remains loaded for gated follow-up"
trap - ERR
