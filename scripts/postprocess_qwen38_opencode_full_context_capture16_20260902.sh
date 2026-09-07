#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
source_archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_capture16_gh200b_20260902
staging=/media/jcole75/8T/arc2026-runs/.qwen38_opencode_full_context_capture16_train_corpus_gh200b_20260902.building
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_capture16_train_corpus_gh200b_20260902
challenges=$repo/data/arc-agi-2_evaluation_challenges.json
panel=$repo/eval_out/qwen38_opencode_full_context_capture16_prepared_20260902/panel.json
state_builder=$repo/scripts/build_opencode_state_action_journal.py
corpus_builder=$repo/scripts/build_opencode_full_context_verifier_awbc_corpus.py
token_auditor=$repo/scripts/audit_opencode_full_context_awbc_tokenization.py
tokenizer=/media/jcole75/8T/arc2026-runs/reference-qwen38-nvfp4-served-tokenizer-20260902
python=$repo/.venv/bin/python

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == jcole75 ]]
[[ -x "$python" && -x /usr/bin/bwrap ]]
[[ -s "$challenges" && -s "$panel" && -s "$state_builder" && -s "$corpus_builder" && -s "$token_auditor" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 9a2a7f5826fad9144df05c809795ddfa34ce0f78936fc0d5097dbbfcfed60935 ]]
[[ "$(sha256sum "$tokenizer/tokenizer.json" | awk '{print $1}')" == 06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523 ]]
[[ "$(sha256sum "$tokenizer/tokenizer_config.json" | awk '{print $1}')" == 529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa ]]
[[ "$(sha256sum "$tokenizer/chat_template.jinja" | awk '{print $1}')" == 12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce ]]

if [[ -s "$archive/POSTPROCESS_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable postprocess archive: $archive"
  exit 0
fi
[[ ! -e "$archive" && ! -e "$staging" ]]

say "waiting for immutable capture audit"
for _ in $(seq 1 360); do
  if [[ -s "$source_archive/AUDIT_COMPLETE" && -s "$source_archive/SHA256SUMS" ]]; then
    break
  fi
  sleep 20
done
[[ -s "$source_archive/AUDIT_COMPLETE" && -s "$source_archive/SHA256SUMS" ]]
(cd "$source_archive" && sha256sum -c --quiet SHA256SUMS)

mkdir "$staging"
mkdir "$staging/frozen"
install -m 0644 "$panel" "$staging/frozen/"
install -m 0755 "$state_builder" "$corpus_builder" "$token_auditor" "$staging/frozen/"

say "reconstructing solver states with the isolated training-only verifier"
"$python" "$state_builder" \
  --events-root "$source_archive/run/scratch" \
  --challenges "$challenges" \
  --output-root "$staging/state_journal" \
  --bwrap-bin /usr/bin/bwrap \
  >"$staging/state_journal.stdout.json"

say "joining exact HTTP contexts to verifier-improving native actions"
"$python" "$corpus_builder" \
  --capture-root "$source_archive/run/http_capture" \
  --state-journal-root "$staging/state_journal" \
  --challenges "$challenges" \
  --panel "$panel" \
  --task-id-field dev_task_ids \
  --expected-model qwen38-nvfp4 \
  --split train \
  --allow-broken-pipe-captures \
  --allow-invalid-nonmutating-tool-captures \
  --output-root "$staging/corpus" \
  >"$staging/corpus.stdout.json"

say "auditing exact served-tokenizer rendering, loss boundary, and 65K context"
"$python" "$token_auditor" \
  --tokenizer-path "$tokenizer" \
  --train-jsonl "$staging/corpus/train.jsonl" \
  --output "$staging/tokenization_audit.json" \
  >"$staging/tokenization_audit.stdout.json"

"$python" - "$staging" "$source_archive" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
source = Path(sys.argv[2])
journal = json.loads((root / "state_journal/summary.json").read_text())
corpus = json.loads((root / "corpus/summary.json").read_text())
tokenization = json.loads((root / "tokenization_audit.json").read_text())
capture = json.loads((source / "audit/summary.json").read_text())
if journal.get("status") != "PASS" or corpus.get("status") != "PASS" or tokenization.get("status") != "PASS":
    raise SystemExit("journal, corpus, or exact tokenization audit did not pass")
if journal["summary"]["tasks"] != 16 or corpus["counts"]["tasks"] != 16:
    raise SystemExit("postprocess panel is not exactly 16 tasks")
if corpus["counts"]["selected_examples"] < 1:
    raise SystemExit("no improving exact-context examples were retained")
if corpus["counts"]["selected_full_pass_examples"] < 1:
    raise SystemExit("no full-training-pass exact-context examples were retained")
if tokenization["counts"]["rows"] != corpus["counts"]["selected_examples"]:
    raise SystemExit("tokenization audit row count differs from selected corpus")
if tokenization["counts"]["over_context_rows"] != 0:
    raise SystemExit("selected corpus contains an over-context training example")
if corpus["label_safety"] != {
    "solutions_file_accepted": False,
    "task_ids_in_model_messages": False,
    "test_inputs_executed_by_builder": False,
    "test_inputs_may_be_visible_in_captured_messages": True,
    "test_outputs_available_to_builder": False,
    "training_outputs_used_for_verifier_weights_only": True,
    "verifier_feedback_returned_to_collection_model": False,
}:
    raise SystemExit("corpus label-safety contract drift")
summary = {
    "format_version": 1,
    "status": "PASS",
    "source_capture_archive": str(source),
    "source_capture_sha256sums_sha256": __import__("hashlib").sha256(
        (source / "SHA256SUMS").read_bytes()
    ).hexdigest(),
    "source_collection_score": capture,
    "state_journal": journal["summary"],
    "corpus": corpus["counts"],
    "tokenization": {
        "counts": tokenization["counts"],
        "token_lengths": tokenization["token_lengths"],
        "max_context": tokenization["max_context"],
        "tokenizer_files": tokenization["tokenizer_files"],
    },
    "promotion": False,
    "next_gate": (
        "collect the frozen five-task exact-context validation split, then train a small "
        "checkpoint sweep and require task-disjoint OpenCode generation gains"
    ),
}
(root / "POSTPROCESS_SUMMARY.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, sort_keys=True))
PY

printf 'status=complete\npromotion=false\n' >"$staging/POSTPROCESS_COMPLETE"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-postprocess.XXXXXX)
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) >"$manifest_tmp"
mv "$manifest_tmp" "$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$staging/SHA256SUMS" | awk '{print $1}')
mv "$staging" "$archive"
chmod -R a-w "$archive"
say "immutable exact-context training corpus complete: $archive; SHA256SUMS SHA $manifest_sha"
