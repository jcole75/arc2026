#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-full-context-capture16-20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_capture16_gh200b_20260902
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
proxy=$bundle/scripts/capture_openai_http_traffic.py
panel=$bundle/eval_out/qwen38_opencode_full_context_capture16_prepared_20260902/panel.json
baseline=$bundle/eval_out/qwen38_opencode_full_context_capture16_prepared_20260902/empty_baseline.json
plan=$bundle/docs/experiments/qwen38_opencode_full_context_capture16_plan_20260902.json
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
expected_container=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
proxy_pid=

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [[ -n "$proxy_pid" ]] && kill -0 "$proxy_pid" 2>/dev/null; then
    kill -TERM "$proxy_pid" 2>/dev/null || true
    wait "$proxy_pid" 2>/dev/null || true
  fi
  if [[ -d "$root" && "$rc" -ne 0 ]]; then
    printf 'rc=%s\nfinished_at=%s\n' "$rc" "$(date -Is)" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 9a3c7f39cedf5e4fcabc2c42a127ca60197efd96e0b03c300267af099af8f62b ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 9a2a7f5826fad9144df05c809795ddfa34ce0f78936fc0d5097dbbfcfed60935 ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == 1324ef6c15412b48724a1cae1d3e718f3ba971f691a2e2b4bf9709981e0edd68 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == e00939aad422e84fc55c9452770a60a659429575a8031f97324964d3ccccc0c8 ]]
[[ "$(sha256sum "$proxy" | awk '{print $1}')" == a463369bff4fb3b4e6736c7ce7c98cb110b850184156c4e871cdbcf31939ccab ]]

python3 - "$panel" "$baseline" "$challenges" <<'PY'
import json
import sys
from pathlib import Path

panel_path, baseline_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
baseline = json.loads(baseline_path.read_text())
challenges = json.loads(challenges_path.read_text())
task_ids = panel["dev_task_ids"]
if len(task_ids) != 16 or len(set(task_ids)) != 16:
    raise SystemExit("collection panel is not exactly 16 distinct tasks")
if set(task_ids) & set(panel["confirm_task_ids"]):
    raise SystemExit("collection and reserved validation panels overlap")
if set(baseline) != set(task_ids):
    raise SystemExit("empty baseline does not exactly match collection panel")
if sum(len(challenges[task_id]["test"]) for task_id in task_ids) != 24:
    raise SystemExit("collection query count changed")
for task_id in task_ids:
    if len(baseline[task_id]) != len(challenges[task_id]["test"]):
        raise SystemExit(f"query count mismatch for {task_id}")
    for query in baseline[task_id]:
        if query != {"attempt_1": [[0]], "attempt_2": [[0]]}:
            raise SystemExit(f"non-empty baseline slot for {task_id}")
if panel["label_safety"]["solutions_file_available_to_generation"] is not False:
    raise SystemExit("label-safety assertion changed")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_.*\.py' \
  '/scripts/run_qwen38_.*ttt.*\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because an evaluator or trainer is active: $pattern" >&2
    exit 17
  fi
done
if ss -ltnH 'sport = :8001' | grep -q .; then
  say 'refusing launch because port 8001 is already in use' >&2
  exit 18
fi

live_container=$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)
[[ "$live_container" == "$expected_container" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$expected_container")" == true ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert [x["id"] for x in json.load(sys.stdin)["data"]] == ["qwen38-nvfp4"]'
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c '
import re,sys
text=sys.stdin.read()
for metric in ("running", "waiting"):
    values=[float(x) for x in re.findall(rf"^vllm:num_requests_{metric}.*? ([0-9.]+)$", text, re.M)]
    assert values and max(values)==0.0, (metric, values)
'
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/launcher.pid"
{
  printf 'started_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-full-context-opencode-capture16-v1\n'
  printf 'task_count=16\nquery_count=24\nconcurrency=8\n'
  printf 'purpose=training_data_collection_not_unbiased_score\n'
  printf 'solutions_in_bundle=false\ntest_output_feedback_to_model=false\n'
  printf 'production_container_id=%s\n' "$expected_container"
  sha256sum "$plan" "$panel" "$baseline" "$challenges" "$runner" "$proxy" \
    "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py"
} >"$root/PROVENANCE_START.txt"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv,noheader >"$root/gpu_before.csv"

python3 -u "$proxy" \
  --listen-host 127.0.0.1 \
  --listen-port 8001 \
  --upstream-host 127.0.0.1 \
  --upstream-port 8000 \
  --capture-root "$root/http_capture" \
  >"$root/proxy.log" 2>&1 &
proxy_pid=$!
printf '%s\n' "$proxy_pid" >"$root/proxy.pid"
for _ in $(seq 1 100); do
  if grep -q 'capture_proxy_ready' "$root/proxy.log" 2>/dev/null; then
    break
  fi
  kill -0 "$proxy_pid"
  sleep 0.1
done
grep -q 'capture_proxy_ready' "$root/proxy.log"
curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models \
  | python3 -c 'import json,sys; assert [x["id"] for x in json.load(sys.stdin)["data"]] == ["qwen38-nvfp4"]'
say "capture proxy is ready; starting unchanged production OpenCode collection"

set +e
timeout --signal=TERM --kill-after=60 4800 \
  env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$baseline" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8001 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 1200 \
  --max-unmodified-solver-steps 6 \
  --detailed-training-feedback \
  --no-write-rescue-timeout 600 \
  --no-write-rescue-variant xhigh \
  --no-write-rescue-max-steps 8 \
  --precommit-timeout 1 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 \
  --precommit-output-limit 1 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --airv-mode single \
  --structured-synthesis-prompt \
  --single-code-only \
  --code-only-phase2-prompt \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 4200 \
  --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" \
  --task-panel dev \
  --prompt-only-test-inputs \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
runner_status=${PIPESTATUS[0]}
set -e

for _ in $(seq 1 120); do
  if curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c '
import re,sys
text=sys.stdin.read()
values=[float(x) for name in ("running","waiting") for x in re.findall(rf"^vllm:num_requests_{name}.*? ([0-9.]+)$",text,re.M)]
raise SystemExit(0 if values and max(values)==0.0 else 1)
'; then
    break
  fi
  sleep 1
done
kill -TERM "$proxy_pid"
wait "$proxy_pid" 2>/dev/null || true
proxy_pid=
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv,noheader >"$root/gpu_after.csv"

[[ "$runner_status" == 0 ]]
[[ -s "$root/records.json" ]]
cp --reflink=auto "$root/records.json" "$root/final.records.json"
python3 - "$root" "$panel" <<'PY'
import json
import sys
from pathlib import Path

root, panel_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
document = json.loads((root / "final.records.json").read_text())
records = document.get("records")
if not isinstance(records, list) or len(records) != 24:
    raise SystemExit(f"records payload is not exactly 24 queries: {type(records)} {len(records) if isinstance(records, list) else None}")
task_ids = panel["dev_task_ids"]
record_task_ids = {str(row.get("task_id")) for row in records}
if record_task_ids != set(task_ids):
    raise SystemExit(f"records do not exactly match panel: {set(task_ids) - record_task_ids}")
capture_dirs = [path for path in (root / "http_capture").iterdir() if path.is_dir()]
results = [json.loads((path / "result.json").read_text()) for path in capture_dirs]
posts = [row for row in results if row["method"] == "POST"]
if len(posts) < len(task_ids):
    raise SystemExit(f"too few captured POST requests: {len(posts)}")
bad = [row for row in results if not row["complete"] or row["error"]]
if bad:
    raise SystemExit(f"incomplete HTTP captures: {bad[:3]}")
summary = {
    "status": "PASS",
    "task_count": len(record_task_ids),
    "query_records": len(records),
    "capture_transactions": len(results),
    "captured_posts": len(posts),
    "request_bytes": sum(row["request_body_bytes"] for row in results),
    "response_bytes": sum(row["response_body_bytes"] for row in results),
    "all_capture_transactions_complete": True,
}
(root / "capture_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)" == "$expected_container" ]]
printf '%s\n' "$(date -Is)" >"$root/REMOTE_GENERATION_COMPLETE"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-capture16-sha256sums.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) >"$manifest_tmp"
mv "$manifest_tmp" "$root/SHA256SUMS"
say "generation and exact HTTP capture are complete"
trap - EXIT INT TERM
