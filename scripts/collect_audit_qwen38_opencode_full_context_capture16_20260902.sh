#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_capture16_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_capture16_gh200b_20260902
staging=/media/jcole75/8T/arc2026-runs/.qwen38_opencode_full_context_capture16_gh200b_20260902.collecting
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
challenges=$repo/data/arc-agi-2_evaluation_challenges.json
panel=$repo/eval_out/qwen38_opencode_full_context_capture16_prepared_20260902/panel.json
plan=$repo/docs/experiments/qwen38_opencode_full_context_capture16_plan_20260902.json
python=$repo/.venv/bin/python

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == jcole75 ]]
[[ -x "$python" ]]
[[ -s "$solutions" && -s "$challenges" && -s "$panel" && -s "$plan" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == 84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 9a2a7f5826fad9144df05c809795ddfa34ce0f78936fc0d5097dbbfcfed60935 ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 9a3c7f39cedf5e4fcabc2c42a127ca60197efd96e0b03c300267af099af8f62b ]]

if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ ! -e "$staging" ]]

say "waiting for remote generation terminal marker"
remote_terminal_status=
while true; do
  state=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "if test -s '$remote_root/REMOTE_GENERATION_COMPLETE'; then echo complete; elif test -s '$remote_root/TRANSPORT_PARTIAL_FINALIZED' -a -s '$remote_root/SHA256SUMS'; then echo transport_partial; elif test -s '$remote_root/FAILED'; then echo failed; else echo running; fi" 2>/dev/null || true)
  case "$state" in
    complete) remote_terminal_status=complete; break ;;
    transport_partial) remote_terminal_status=transport_partial; break ;;
    failed)
      say "remote generation failed; preserving remote evidence without scoring" >&2
      exit 20
      ;;
  esac
  sleep 20
done

say "verifying remote result checksum manifest and restored production ownership"
ssh "$host" bash -s -- "$remote_root" <<'SH'
set -e
cd "$1"
sha256sum -c --quiet SHA256SUMS
SH
ssh "$host" "
  set -e
  test \"\$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)\" = f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c 'import re,sys; t=sys.stdin.read(); v=[float(x) for n in (\"running\",\"waiting\") for x in re.findall(rf\"^vllm:num_requests_{n}.*? ([0-9.]+)$\",t,re.M)]; assert v and max(v)==0'
"

mkdir "$staging"
rsync -a --protect-args "$host:$remote_root/" "$staging/run/"
(cd "$staging/run" && sha256sum -c --quiet SHA256SUMS)
mkdir "$staging/frozen" "$staging/audit"
install -m 0644 "$panel" "$plan" "$staging/frozen/"
install -m 0755 \
  "$repo/scripts/launch_gh200b_qwen38_opencode_full_context_capture16_20260902.sh" \
  "$repo/scripts/capture_openai_http_traffic.py" \
  "$repo/scripts/audit_openai_http_capture.py" \
  "$repo/scripts/independent_rescore_opencode_records.py" \
  "$repo/scripts/audit_opencode_sandbox_run.py" \
  "$staging/frozen/"

say "auditing exact HTTP captures and scoring frozen outputs host-side"
"$python" "$repo/scripts/audit_openai_http_capture.py" \
  --capture-root "$staging/run/http_capture" \
  --expected-model qwen38-nvfp4 \
  --minimum-chat-posts 16 \
  --allow-broken-pipe-captures \
  --output "$staging/audit/http_capture.json" \
  >"$staging/audit/http_capture.stdout.json"
"$python" "$repo/scripts/independent_rescore_opencode_records.py" \
  --records "$staging/run/final.records.json" \
  --solutions "$solutions" \
  --output "$staging/audit/independent_score.json" \
  >"$staging/audit/independent_score.stdout.json"
"$python" "$repo/scripts/audit_opencode_sandbox_run.py" \
  --records "$staging/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$staging/run/scratch" \
  --runtime-tool "$repo/src/modules/arc_tools.py" \
  --output "$staging/audit/sandbox.json" \
  >"$staging/audit/sandbox.stdout.json"

"$python" - "$staging" "$remote_terminal_status" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
remote_terminal_status = sys.argv[2]
score = json.loads((root / "audit/independent_score.json").read_text())
capture = json.loads((root / "audit/http_capture.json").read_text())
sandbox = json.loads((root / "audit/sandbox.json").read_text())
records_document = json.loads((root / "run/final.records.json").read_text())
tokens_by_task = {}
for row in records_document["records"]:
    task_id = str(row["task_id"])
    if row.get("output_tokens") is not None:
        tokens_by_task[task_id] = max(
            tokens_by_task.get(task_id, 0), int(row["output_tokens"])
        )
expected = {
    "task_count": 16,
    "query_count": 24,
    "protocol_clean_tasks": 16,
    "successful_forbidden_executions": 0,
}
for key, value in expected.items():
    if score.get(key) != value:
        raise SystemExit(f"independent score audit failed {key}: {score.get(key)} != {value}")
if capture.get("status") not in {"PASS", "PASS_WITH_EXPLICIT_BROKEN_PIPE"} or capture.get("chat_posts", 0) < 16:
    raise SystemExit("HTTP capture audit did not pass")
if not capture.get("contains_multi_turn_request") or not capture.get("contains_native_tool_schema"):
    raise SystemExit("HTTP capture lacks full agent-context evidence")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("sandbox audit found successful forbidden access")
if (sandbox.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("sandbox workspace audit found an issue")
if not (sandbox.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("runtime tool audit is not clean")
summary = {
    "format_version": 1,
    "status": "PASS_WITH_TRANSPORT_PARTIAL" if remote_terminal_status == "transport_partial" else "PASS",
    "role": "training-data collection; not an unbiased score estimate",
    "remote_terminal_status": remote_terminal_status,
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "strict_top2_points": score["strict_top2_points"],
    "exact_top2_tasks": score["fully_solved_tasks_top2"],
    "query_hits_top2": score["query_top2"],
    "error_queries": score["error_queries"],
    "orchestrator_wall_seconds": score["orchestrator_wall_seconds"],
    "output_tokens": sum(tokens_by_task.values()),
    "points_per_wall_hour": (
        score["official_top2_points"] * 3600 / score["orchestrator_wall_seconds"]
        if score["orchestrator_wall_seconds"] > 0
        else None
    ),
    "http_chat_posts": capture["chat_posts"],
    "http_request_bytes": capture["request_bytes"],
    "http_response_bytes": capture["response_bytes"],
    "explicit_broken_pipe_transactions": capture["explicit_broken_pipe_transactions"],
    "protocol_clean": True,
    "label_safety": {
        "solutions_opened_after_generation_freeze": True,
        "solutions_available_to_remote_generation": False,
        "test_execution_feedback_returned_to_model": False,
    },
    "next_action": "build full-context verifier-weighted native-action corpus; do not promote model or notebook from this collection run",
}
(root / "audit/summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, sort_keys=True))
PY

printf 'status=complete\nprotocol=qwen38-full-context-opencode-capture16-v1\nremote_terminal_status=%s\npromotion=false\n' \
  "$remote_terminal_status" >"$staging/AUDIT_COMPLETE"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-capture16-archive.XXXXXX)
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) >"$manifest_tmp"
mv "$manifest_tmp" "$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$staging/SHA256SUMS" | awk '{print $1}')
mv "$staging" "$archive"
chmod -R a-w "$archive"
ssh "$host" bash -s -- "$remote_root" "$manifest_sha" <<'SH'
set -e
printf 'status=complete\narchive_sha256sums_sha=%s\n' "$2" >"$1/LOCAL_AUDIT_COMPLETE"
SH
say "immutable full-context capture archive complete: $archive; SHA256SUMS SHA $manifest_sha"
