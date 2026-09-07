#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_validation5_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_validation5_gh200b_20260902
staging=/media/jcole75/8T/arc2026-runs/.qwen38_opencode_full_context_validation5_gh200b_20260902.collecting
training_archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_capture16_train_corpus_gh200b_20260902
tokenizer=/media/jcole75/8T/arc2026-runs/reference-qwen38-nvfp4-served-tokenizer-20260902
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
challenges=$repo/data/arc-agi-2_evaluation_challenges.json
panel=$repo/eval_out/qwen38_opencode_full_context_validation5_prepared_20260902/panel.json
plan=$repo/docs/experiments/qwen38_opencode_full_context_validation5_plan_20260902.json
state_builder=$repo/scripts/build_opencode_state_action_journal.py
corpus_builder=$repo/scripts/build_opencode_full_context_verifier_awbc_corpus.py
token_auditor=$repo/scripts/audit_opencode_full_context_awbc_tokenization.py
python=$repo/.venv/bin/python

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == jcole75 ]]
[[ -x "$python" ]]
[[ -s "$solutions" && -s "$challenges" && -s "$panel" && -s "$plan" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == 84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 9225006dfbc44b05506c1f392489ccdc4e01df06e404daf690e77eed745541ea ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == eac2c45e9b570c0d0d51bd90539307bd8d1ee40265907dfd59523658e75ecc9d ]]
[[ -s "$training_archive/POSTPROCESS_COMPLETE" && -s "$training_archive/SHA256SUMS" ]]
(cd "$training_archive" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$tokenizer/tokenizer.json" | awk '{print $1}')" == 06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523 ]]
[[ "$(sha256sum "$tokenizer/tokenizer_config.json" | awk '{print $1}')" == 529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa ]]
[[ "$(sha256sum "$tokenizer/chat_template.jinja" | awk '{print $1}')" == 12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce ]]

if [[ -s "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable validation archive: $archive"
  exit 0
fi
[[ ! -e "$archive" && ! -e "$staging" ]]

say 'waiting for remote validation generation terminal marker'
while true; do
  state=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "if test -s '$remote_root/REMOTE_GENERATION_COMPLETE'; then echo complete; elif test -s '$remote_root/FAILED'; then echo failed; else echo running; fi" 2>/dev/null || true)
  case "$state" in
    complete) break ;;
    failed)
      say 'remote validation generation failed; preserving remote evidence without scoring' >&2
      exit 20
      ;;
  esac
  sleep 20
done

say 'verifying remote checksum manifest and unchanged production ownership'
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
  "$repo/scripts/launch_gh200b_qwen38_opencode_full_context_validation5_20260902.sh" \
  "$repo/scripts/capture_openai_http_traffic.py" \
  "$repo/scripts/audit_openai_http_capture.py" \
  "$state_builder" \
  "$corpus_builder" \
  "$token_auditor" \
  "$repo/scripts/independent_rescore_opencode_records.py" \
  "$repo/scripts/audit_opencode_sandbox_run.py" \
  "$staging/frozen/"

say 'auditing exact captures and reconstructing validation transitions without solutions'
"$python" "$repo/scripts/audit_openai_http_capture.py" \
  --capture-root "$staging/run/http_capture" \
  --expected-model qwen38-nvfp4 \
  --minimum-chat-posts 5 \
  --allow-broken-pipe-captures \
  --output "$staging/audit/http_capture.json" \
  >"$staging/audit/http_capture.stdout.json"
"$python" "$state_builder" \
  --events-root "$staging/run/scratch" \
  --challenges "$challenges" \
  --output-root "$staging/state_journal" \
  --bwrap-bin /usr/bin/bwrap \
  >"$staging/audit/state_journal.stdout.json"
set +e
"$python" "$corpus_builder" \
  --capture-root "$staging/run/http_capture" \
  --state-journal-root "$staging/state_journal" \
  --challenges "$challenges" \
  --panel "$panel" \
  --task-id-field validation_task_ids \
  --expected-model qwen38-nvfp4 \
  --split validation \
  --allow-broken-pipe-captures \
  --allow-invalid-nonmutating-tool-captures \
  --output-root "$staging/corpus" \
  >"$staging/audit/corpus.stdout.json" 2>"$staging/audit/corpus.stderr.log"
corpus_status=$?
set -e
printf 'rc=%s\n' "$corpus_status" >"$staging/audit/corpus.exit"
corpus_outcome=PASS
if (( corpus_status != 0 )); then
  if grep -Fxq 'no verifier-improving full-context examples were selected' \
    "$staging/audit/corpus.stderr.log"; then
    corpus_outcome=NO_SELECTED_EXAMPLES
  else
    say 'validation corpus build failed for a reason other than an empty selection' >&2
    exit "$corpus_status"
  fi
fi
if (( corpus_status == 0 )); then
  "$python" "$token_auditor" \
    --tokenizer-path "$tokenizer" \
    --train-jsonl "$training_archive/corpus/train.jsonl" \
    --validation-jsonl "$staging/corpus/validation.jsonl" \
    --output "$staging/audit/tokenization.json" \
    >"$staging/audit/tokenization.stdout.json"
fi

say 'scoring frozen validation outputs host-side after transition reconstruction'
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

"$python" - "$staging" "$corpus_status" "$corpus_outcome" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
corpus_status = int(sys.argv[2])
corpus_outcome = sys.argv[3]
score = json.loads((root / "audit/independent_score.json").read_text())
capture = json.loads((root / "audit/http_capture.json").read_text())
sandbox = json.loads((root / "audit/sandbox.json").read_text())
journal = json.loads((root / "state_journal/summary.json").read_text())
records = json.loads((root / "run/final.records.json").read_text())["records"]
for key, expected in {
    "task_count": 5,
    "query_count": 9,
    "protocol_clean_tasks": 5,
    "successful_forbidden_executions": 0,
}.items():
    if score.get(key) != expected:
        raise SystemExit(f"score audit mismatch {key}: {score.get(key)} != {expected}")
if capture.get("status") not in {"PASS", "PASS_WITH_EXPLICIT_BROKEN_PIPE"} or capture.get("chat_posts", 0) < 5:
    raise SystemExit("HTTP capture audit did not pass")
if not capture.get("contains_multi_turn_request") or not capture.get("contains_native_tool_schema"):
    raise SystemExit("HTTP capture lacks full agent-context evidence")
if journal.get("status") != "PASS" or journal["summary"]["tasks"] != 5:
    raise SystemExit("state/action journal audit did not pass")
if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
    raise SystemExit("sandbox audit found successful forbidden access")
if (sandbox.get("workspace_audit") or {}).get("issue_count", 0) != 0:
    raise SystemExit("sandbox workspace audit found an issue")
if not (sandbox.get("runtime_tool_audit") or {}).get("clean"):
    raise SystemExit("runtime tool audit is not clean")
tokens_by_task = {}
for row in records:
    if row.get("output_tokens") is not None:
        task_id = str(row["task_id"])
        tokens_by_task[task_id] = max(tokens_by_task.get(task_id, 0), int(row["output_tokens"]))
reported_output_tokens = sum(tokens_by_task.values())
if reported_output_tokens == 0:
    reported_output_tokens = int(journal["summary"].get("turn_output_tokens") or 0)
corpus = None
tokenization = None
if corpus_status == 0:
    corpus = json.loads((root / "corpus/summary.json").read_text())
    if corpus.get("status") != "PASS" or corpus["counts"]["tasks"] != 5:
        raise SystemExit("validation corpus summary drift")
    tokenization = json.loads((root / "audit/tokenization.json").read_text())
    if tokenization.get("status") != "PASS" or tokenization["counts"]["over_context_rows"] != 0:
        raise SystemExit("combined train/validation exact tokenization audit did not pass")
    if tokenization["counts"]["validation_rows"] != corpus["counts"]["selected_examples"]:
        raise SystemExit("validation tokenization row count differs from selected corpus")
summary = {
    "format_version": 1,
    "status": "PASS",
    "role": "task-disjoint validation-trajectory collection; not unbiased score evidence",
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "strict_top2_points": score["strict_top2_points"],
    "exact_top2_tasks": score["fully_solved_tasks_top2"],
    "query_hits_top2": score["query_top2"],
    "error_queries": score["error_queries"],
    "orchestrator_wall_seconds": score["orchestrator_wall_seconds"],
    "output_tokens": reported_output_tokens,
    "http_chat_posts": capture["chat_posts"],
    "explicit_broken_pipe_transactions": capture["explicit_broken_pipe_transactions"],
    "state_journal": journal["summary"],
    "validation_corpus_status": corpus_outcome,
    "validation_corpus": corpus["counts"] if corpus else None,
    "combined_tokenization": {
        "counts": tokenization["counts"],
        "token_lengths": tokenization["token_lengths"],
        "max_context": tokenization["max_context"],
        "tokenizer_files": tokenization["tokenizer_files"],
    } if tokenization else None,
    "protocol_clean": True,
    "label_safety": {
        "corpus_built_before_solution_scoring": True,
        "solutions_available_to_remote_generation": False,
        "test_inputs_executed_by_corpus_builder": False,
        "test_execution_feedback_returned_to_model": False,
    },
    "promotion": False,
}
(root / "audit/summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, sort_keys=True))
PY

printf 'status=complete\nprotocol=qwen38-full-context-opencode-validation5-capture-v1\npromotion=false\n' >"$staging/AUDIT_COMPLETE"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-validation5-archive.XXXXXX)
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
say "immutable full-context validation archive complete: $archive; SHA256SUMS SHA $manifest_sha"
