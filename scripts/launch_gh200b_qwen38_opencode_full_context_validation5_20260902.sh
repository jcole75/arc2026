#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${QWEN38_VALIDATION_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-opencode-full-context-validation5-20260902}
root=${QWEN38_VALIDATION_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_validation5_gh200b_20260902}
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
proxy=$bundle/scripts/capture_openai_http_traffic.py
panel=$bundle/eval_out/qwen38_opencode_full_context_validation5_prepared_20260902/panel.json
baseline=$bundle/eval_out/qwen38_opencode_full_context_validation5_prepared_20260902/empty_baseline.json
plan=$bundle/docs/experiments/qwen38_opencode_full_context_validation5_plan_20260902.json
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
[[ "$(sha256sum "$plan" | awk '{print $1}')" == eac2c45e9b570c0d0d51bd90539307bd8d1ee40265907dfd59523658e75ecc9d ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 9225006dfbc44b05506c1f392489ccdc4e01df06e404daf690e77eed745541ea ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == e559867f02620b6015c8cd6ef92c4a6d64a8fed9b84a6204ff40cdacd851c5a2 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == e00939aad422e84fc55c9452770a60a659429575a8031f97324964d3ccccc0c8 ]]
[[ "$(sha256sum "$proxy" | awk '{print $1}')" == a463369bff4fb3b4e6736c7ce7c98cb110b850184156c4e871cdbcf31939ccab ]]
if find "$bundle" -type f -name '*evaluation_solutions*' -print -quit | grep -q .; then
  say 'refusing validation launch because a solution-label file is present' >&2
  exit 16
fi

python3 - "$panel" "$baseline" "$challenges" <<'PY'
import json
import sys
from pathlib import Path

panel_path, baseline_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
baseline = json.loads(baseline_path.read_text())
challenges = json.loads(challenges_path.read_text())
expected = ["d35bdbdc", "3dc255db", "16de56c4", "31f7f899", "4c3d4a41"]
task_ids = panel["dev_task_ids"]
if task_ids != expected or panel["validation_task_ids"] != expected:
    raise SystemExit("validation panel task order changed")
if panel["confirm_task_ids"] != [] or len(set(task_ids)) != 5:
    raise SystemExit("validation panel shape changed")
if set(baseline) != set(task_ids):
    raise SystemExit("empty baseline does not exactly match validation panel")
if sum(len(challenges[task_id]["test"]) for task_id in task_ids) != 9:
    raise SystemExit("validation query count changed")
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
for _ in 1 2; do
  curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c '
import re,sys
text=sys.stdin.read()
for metric in ("running", "waiting"):
    values=[float(x) for x in re.findall(rf"^vllm:num_requests_{metric}.*? ([0-9.]+)$", text, re.M)]
    assert values and max(values)==0.0, (metric, values)
'
  sleep 3
done
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/launcher.pid"
{
  printf 'started_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-full-context-opencode-validation5-capture-v1\n'
  printf 'task_count=5\nquery_count=9\nconcurrency=5\n'
  printf 'purpose=task_disjoint_validation_data_collection_not_unbiased_score\n'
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
say 'capture proxy is ready; starting unchanged production OpenCode validation collection'

set +e
timeout --signal=TERM --kill-after=60 2400 \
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
  --concurrency 5 \
  --deadline-seconds 2100 \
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
if not isinstance(records, list) or len(records) != 9:
    raise SystemExit("records payload is not exactly 9 queries")
task_ids = panel["dev_task_ids"]
if {str(row.get("task_id")) for row in records} != set(task_ids):
    raise SystemExit("records do not exactly match validation panel")
capture_dirs = [path for path in (root / "http_capture").iterdir() if path.is_dir()]
results = [json.loads((path / "result.json").read_text()) for path in capture_dirs]
posts = [row for row in results if row["method"] == "POST"]
if len(posts) < len(task_ids):
    raise SystemExit("too few captured POST requests")
bad = [row for row in results if not row["complete"] or row["error"]]
for row in bad:
    if not (
        row.get("complete") is False
        and row.get("error") == "BrokenPipeError: [Errno 32] Broken pipe"
        and row.get("method") == "POST"
        and str(row.get("path", "")).split("?", 1)[0] == "/v1/chat/completions"
        and int(row.get("upstream_status") or 0) == 200
        and int(row.get("response_body_bytes") or 0) > 0
    ):
        raise SystemExit(f"unexpected incomplete HTTP capture: {row}")
summary = {
    "status": "PASS_WITH_EXPLICIT_BROKEN_PIPE" if bad else "PASS",
    "task_count": len(task_ids),
    "query_records": len(records),
    "capture_transactions": len(results),
    "captured_posts": len(posts),
    "request_bytes": sum(row["request_body_bytes"] for row in results),
    "response_bytes": sum(row["response_body_bytes"] for row in results),
    "all_capture_transactions_complete": not bad,
    "explicit_broken_pipe_transactions": len(bad),
    "explicit_broken_pipe_sequences": [int(row["sequence"]) for row in bad],
    "explicit_broken_pipe_response_bytes": sum(int(row["response_body_bytes"]) for row in bad),
}
(root / "capture_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
if bad:
    (root / "TRANSPORT_PARTIAL").write_text(
        "status=explicit_broken_pipe_streams\npartial_streams_excluded_from_corpus_examples=true\n"
    )
PY

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)" == "$expected_container" ]]
printf '%s\n' "$(date -Is)" >"$root/REMOTE_GENERATION_COMPLETE"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-validation5-sha256sums.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) >"$manifest_tmp"
mv "$manifest_tmp" "$root/SHA256SUMS"
say 'validation generation and exact HTTP capture are complete'
trap - EXIT INT TERM
