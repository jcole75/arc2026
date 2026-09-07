#!/usr/bin/env bash
set -Eeuo pipefail

# Controller-side collector/finalizer for the prepared Round-A bundle.  It
# does not start a model or execute anything remotely until the remote launcher
# has sealed all 52 label-blind responses and restored production.
repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_plan_20260902.json
selector_plan=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_20260902.json
runner=$repo/scripts/run_qwen38_native_write_proposal_screen.py
scorer=$repo/scripts/score_qwen38_awbc_checkpoint_selector_round_a.py
selector=$repo/scripts/select_qwen38_awbc_checkpoint_selector_round_a.py
protocol=$repo/scripts/eval_opencode_precommit_reconcile_arc2.py
harness=$repo/src/modules/opencode_arc_runner.py
write_builder=$repo/scripts/build_opencode_write_tool_awbc_corpus.py
common_builder=$repo/scripts/build_opencode_verifier_awbc_corpus.py
challenges=$repo/data/arc-agi-2_evaluation_challenges.json
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
corpus_manifest=$repo/eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902/manifest.json
corpus_checksums=$repo/eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902/SHA256SUMS
validation=$repo/eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902/validation.jsonl
production_gate_erratum=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_seed_erratum_20260902.json
scorer_erratum=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_round_a_scorer_erratum_20260902.json
adapter_hashes=$repo/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_adapter_hashes_20260902.json
expected_plan_sha=a10abd47e48e992897f3694640a089d7dd5c57de0054102f4de1481e17319872
expected_selector_plan_sha=ab144d16456256d5c3a7a333dab969f6afdb1ca20347005dc2df7fb8de664090
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_solutions_sha=84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1
expected_validation_sha=b183c68dd7b8a446c99039b5ef83416b99924c49ea1f0d027bd1ce53e369ddaf
expected_corpus_manifest_sha=815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267
expected_corpus_checksums_sha=312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be
expected_manifest_json_sha=815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267
expected_sha256sums_sha=312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be
expected_production_gate_erratum_sha=341ecad4a48d6ffe2d3bb2c6caac41182505c105bef3a02fb6da055f530baa6d
expected_scorer_erratum_sha=f5ee235e3071c5a850b3b85d6164485bd0918563ebabc810ec433d1614de7b20
expected_tool_schema_sha=a59cb12c421d388a7269339505f3ff47fa9e69df4766d8abf09365695ec29ef6
expected_config_sha=191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab
expected_tokenizer_config_sha=b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27
expected_chat_template_sha=c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041
expected_model_config_transformers_version=5.8.0.dev0
expected_longest_prompt_task_id=97d7923e
expected_longest_prompt_tokens=2236
expected_longest_rendered_prompt_sha=b51a3d878cdb48c37e48f76ffb1936b1bfa2011001f123d85affdfe50125b945
expected_longest_prompt_token_ids_sha=5a7152572803978393d28b792f5e5b3b0ccc8e485892c48b26574a5998ac4b88
expected_stage_manifest_sha=7cc542c46e5dc4bafb383bc2157d079ff6ffe2377472d24f00823be45f50910e
production_container=qwen38-nvfp4-opencode-taskgroup-c30
production_container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_runner_sha=9e4f02a9cd4d1260a8bec3b69765de08db5bdb3dc4b8df3117a65ae266e43470
expected_scorer_sha=362f5b27c7ebc126e41fc286d404ce129c0b87a8376b00a1ab04b9beed6afd0d
expected_selector_sha=db43ff3a8ee9800b535d2bf818d0086a7167feff95259ee56a031e86786f0f28
expected_common_builder_sha=0780ff0bceb8a1c00cb66f1a45519eb64096130e8724a0003be658f13dc8b6fa
expected_sweep_checksum_sha=5b676ffe1b832297e238a0c47956bfbd54349610608fc3f4077130be6de3c253
expected_sweep_archive_sha=a07b9ddf29b6b848e1172a85abcbbcd25cc8fa6e0da313e5417305b8da7a43dd
expected_adapter_hash_binding_sha=30d22a57b6052b95a3eda1cd9c0c086657913c45850e5bab8d124e5eb23b5d69
service_name=arc-gh200b-qwen38-awbc-checkpoint-selector-round-a-20260902.service

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
sha() { sha256sum "$1" | awk '{print $1}'; }
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$archive" && ! -e "$staging" ]]
[[ -f "$plan" && "$(sha "$plan")" == "$expected_plan_sha" ]]
[[ -f "$selector_plan" && "$(sha "$selector_plan")" == "$expected_selector_plan_sha" ]]
[[ -f "$common_builder" && "$(sha "$common_builder")" == "$expected_common_builder_sha" ]]
[[ -f "$challenges" && "$(sha "$challenges")" == "$expected_challenges_sha" ]]
[[ -f "$solutions" && "$(sha "$solutions")" == "$expected_solutions_sha" ]]
[[ -f "$corpus_manifest" && "$(sha "$corpus_manifest")" == "$expected_manifest_json_sha" ]]
[[ -f "$corpus_checksums" && "$(sha "$corpus_checksums")" == "$expected_sha256sums_sha" ]]
[[ -f "$validation" && "$(sha "$validation")" == "$expected_validation_sha" ]]
[[ -f "$production_gate_erratum" && "$(sha "$production_gate_erratum")" == "$expected_production_gate_erratum_sha" ]]
[[ -f "$scorer_erratum" && "$(sha "$scorer_erratum")" == "$expected_scorer_erratum_sha" ]]
[[ -f "$adapter_hashes" && "$(sha "$adapter_hashes")" == "$expected_adapter_hash_binding_sha" ]]
[[ -f "$runner" && "$(sha "$runner")" == "$expected_runner_sha" ]]
[[ -f "$scorer" && "$(sha "$scorer")" == "$expected_scorer_sha" ]]
[[ -f "$selector" && "$(sha "$selector")" == "$expected_selector_sha" ]]
[[ "$(PYTHONPATH="$repo" python3 -c 'from scripts.run_qwen38_native_write_proposal_screen import WRITE_TOOL, canonical_sha256; print(canonical_sha256(WRITE_TOOL))')" == "$expected_tool_schema_sha" ]]
EXPECTED_CORPUS_MANIFEST_SHA="$expected_corpus_manifest_sha" EXPECTED_CORPUS_CHECKSUMS_SHA="$expected_corpus_checksums_sha" python3 - "$corpus_manifest" "$production_gate_erratum" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

corpus, erratum = (json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:])
action_alignment = corpus.get("action_alignment") or {}
# The immutable file and checksum-manifest hashes are verified by the shell
# preflight above.  This older corpus manifest predates embedded self-hash
# fields, so absence is valid; a conflicting embedded value is not.
assert corpus.get("manifest_json_sha256") in (None, os.environ["EXPECTED_CORPUS_MANIFEST_SHA"])
assert corpus.get("sha256sums_sha256") in (None, os.environ["EXPECTED_CORPUS_CHECKSUMS_SHA"])
assert action_alignment.get("full_production_context_alignment") is False
assert "verifier journal" in str(action_alignment.get("limitation") or "")
assert erratum.get("scope", {}).get("training_sweep_changed") is False
assert erratum.get("scope", {}).get("checkpoint_selector_round_a_changed") is False
assert erratum.get("scope", {}).get("checkpoint_selector_round_b_changed") is False
assert erratum.get("scope", {}).get("later_production_gate_must_bind_this_erratum") is True
PY
EXPECTED_SWEEP_CHECKSUM_SHA="$expected_sweep_checksum_sha" EXPECTED_SWEEP_ARCHIVE_SHA="$expected_sweep_archive_sha" python3 - "$adapter_hashes" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

binding = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert binding.get("status") == "terminal_audit_bound"
assert binding.get("count") == 12
assert len(binding.get("hashes") or {}) == 12
assert binding.get("source_sweep_remote_sha256sums_sha256") == os.environ["EXPECTED_SWEEP_CHECKSUM_SHA"]
assert binding.get("source_sweep_archive_sha256sums_sha256") == os.environ["EXPECTED_SWEEP_ARCHIVE_SHA"]
PY

deadline=$(($(date +%s) + 20000))
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED' || test -s '$remote/DEPENDENCY_FAILED'"; then
    say 'remote launcher failed; leaving remote artifacts untouched for diagnosis'
    exit 20
  fi
  [[ $(date +%s) -lt $deadline ]]
  sleep 30
done
terminal_marker=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "cat '$remote/REMOTE_GENERATION_COMPLETE'")
TERMINAL_MARKER="$terminal_marker" python3 - <<'PY'
from __future__ import annotations

import os
import re

text = os.environ["TERMINAL_MARKER"]
lines = text.splitlines()
expected_keys = {"utc", "status", "arms", "requests", "tasks_per_arm", "solutions_sent_to_model", "test_inputs_sent_to_model"}
if len(lines) != len(expected_keys):
    raise SystemExit("remote terminal marker has an unexpected line count")
fields: dict[str, str] = {}
for line in lines:
    key, separator, value = line.partition("=")
    if not separator or not key or key in fields:
        raise SystemExit(f"malformed or duplicate remote terminal marker line: {line!r}")
    fields[key] = value
if set(fields) != expected_keys:
    raise SystemExit(f"remote terminal marker keys differ: {sorted(fields)}")
if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", fields["utc"]):
    raise SystemExit("remote terminal marker timestamp is invalid")
for key, value in {
    "status": "complete",
    "arms": "13",
    "requests": "52",
    "tasks_per_arm": "4",
    "solutions_sent_to_model": "false",
    "test_inputs_sent_to_model": "false",
}.items():
    if fields[key] != value:
        raise SystemExit(f"remote terminal marker {key} is not {value!r}")
PY
restored_marker=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "cat '$remote/SERVER_RESTORED'")
EXPECTED_PRODUCTION_CONTAINER="$production_container" EXPECTED_PRODUCTION_CONTAINER_ID="$production_container_id" RESTORED_MARKER="$restored_marker" python3 - <<'PY'
from __future__ import annotations

import os
import re

text = os.environ["RESTORED_MARKER"]
lines = text.splitlines()
expected_keys = {"utc", "container", "container_id", "model", "requests_running", "requests_waiting"}
if len(lines) != len(expected_keys):
    raise SystemExit("remote restore marker has an unexpected line count")
fields: dict[str, str] = {}
for line in lines:
    key, separator, value = line.partition("=")
    if not separator or not key or key in fields:
        raise SystemExit(f"malformed or duplicate remote restore marker line: {line!r}")
    fields[key] = value
if set(fields) != expected_keys:
    raise SystemExit(f"remote restore marker keys differ: {sorted(fields)}")
if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", fields["utc"]):
    raise SystemExit("remote restore marker timestamp is invalid")
for key, value in {
    "container": os.environ["EXPECTED_PRODUCTION_CONTAINER"],
    "container_id": os.environ["EXPECTED_PRODUCTION_CONTAINER_ID"],
    "model": "qwen38-nvfp4",
    "requests_running": "0",
    "requests_waiting": "0",
}.items():
    if fields[key] != value:
        raise SystemExit(f"remote restore marker {key} is not {value!r}")
PY
ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
  "test -s '$remote/SERVER_RESTORED'; test ! -e '$remote/FAILED'; test ! -e '$remote/DEPENDENCY_FAILED'; ! systemctl is-active --quiet '$service_name'; cd '$remote'; sha256sum -c --quiet SHA256SUMS"

mkdir -p "$staging/remote" "$staging/frozen" "$staging/scores"
rsync -a --numeric-ids --timeout=30 "$host:$remote/" "$staging/remote/"

export EXPECTED_PLAN_SHA="$expected_plan_sha"
export EXPECTED_STAGE_MANIFEST_SHA="$expected_stage_manifest_sha"
export EXPECTED_CONFIG_SHA="$expected_config_sha"
export EXPECTED_TOKENIZER_CONFIG_SHA="$expected_tokenizer_config_sha"
export EXPECTED_CHAT_TEMPLATE_SHA="$expected_chat_template_sha"
export EXPECTED_TRANSFORMERS_VERSION="$expected_model_config_transformers_version"
export EXPECTED_LONGEST_TASK_ID="$expected_longest_prompt_task_id"
export EXPECTED_LONGEST_PROMPT_TOKENS="$expected_longest_prompt_tokens"
export EXPECTED_LONGEST_RENDERED_SHA="$expected_longest_rendered_prompt_sha"
export EXPECTED_LONGEST_TOKEN_IDS_SHA="$expected_longest_prompt_token_ids_sha"
export EXPECTED_CORPUS_MANIFEST_SHA="$expected_corpus_manifest_sha"
export EXPECTED_SWEEP_CHECKSUM_SHA="$expected_sweep_checksum_sha"
export EXPECTED_ADAPTER_HASH_BINDING_SHA="$expected_adapter_hash_binding_sha"
python3 - "$staging/remote" <<'PY'
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
manifest = root / "SHA256SUMS"
if not manifest.is_file():
    raise SystemExit("remote SHA256SUMS is missing")
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    fields = line.split(maxsplit=1)
    if len(fields) != 2:
        raise SystemExit(f"malformed checksum line: {line!r}")
    expected, name = fields
    if name.startswith("*"):
        name = name[1:]
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise SystemExit(f"unsafe checksum path: {name!r}")
    path = (root / relative).resolve()
    if root not in path.parents:
        raise SystemExit(f"checksum path escapes remote root: {name!r}")
    if not path.is_file():
        raise SystemExit(f"checksum target is missing: {name!r}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"checksum mismatch: {name!r}")
PY
[[ -s "$staging/remote/REMOTE_GENERATION_COMPLETE" ]]
[[ -s "$staging/remote/SERVER_RESTORED" ]]
[[ $(find "$staging/remote" -mindepth 1 -maxdepth 1 -type d -name 'generation_*' -printf '%f\n' | sort | wc -l) == 13 ]]
python3 - "$staging/remote" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

expected_files = {
    "qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_plan_20260902.json": os.environ["EXPECTED_PLAN_SHA"],
    "STAGE_SHA256SUMS": os.environ["EXPECTED_STAGE_MANIFEST_SHA"],
    "docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_adapter_hashes_20260902.json": "30d22a57b6052b95a3eda1cd9c0c086657913c45850e5bab8d124e5eb23b5d69",
    "corpus/manifest.json": "815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267",
    "corpus/SHA256SUMS": "312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be",
    "docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_seed_erratum_20260902.json": "341ecad4a48d6ffe2d3bb2c6caac41182505c105bef3a02fb6da055f530baa6d",
}
for relative, expected in expected_files.items():
    path = root / relative
    if not path.is_file() or sha(path) != expected:
        raise SystemExit(f"remote provenance mismatch: {relative}")

adapter = json.loads((root / "ADAPTER_MANIFEST.json").read_text(encoding="utf-8"))
if (
    adapter.get("status") != "complete"
    or len(adapter.get("adapter_files") or []) != 24
    or len(adapter.get("checkpoint_files") or []) != 36
):
    raise SystemExit("remote adapter manifest is incomplete")
for key, expected in {
    "sweep_plan_sha256": "ab4f9344a63a7e34871789d56097457b5c6ae18e6400517d15dd850ee09c1f49",
    "sweep_manifest_sha256": "312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be",
    "sweep_checksum_manifest_sha256": os.environ["EXPECTED_SWEEP_CHECKSUM_SHA"],
    "sha256sums_sha256": os.environ["EXPECTED_SWEEP_CHECKSUM_SHA"],
    "corpus_manifest_json_sha256": os.environ["EXPECTED_CORPUS_MANIFEST_SHA"],
    "corpus_data_manifest_sha256": os.environ["EXPECTED_CORPUS_MANIFEST_SHA"],
}.items():
    if adapter.get(key) != expected:
        raise SystemExit(f"remote adapter provenance field differs: {key}")

binding_path = root / "adapter_hash_binding.json"
if sha(binding_path) != os.environ["EXPECTED_ADAPTER_HASH_BINDING_SHA"]:
    raise SystemExit("remote adapter hash binding differs")
binding = json.loads(binding_path.read_text(encoding="utf-8"))
if binding.get("status") != "terminal_audit_bound" or binding.get("count") != 12:
    raise SystemExit("remote adapter hash binding is incomplete")
if binding.get("source_sweep_remote_sha256sums_sha256") != os.environ["EXPECTED_SWEEP_CHECKSUM_SHA"]:
    raise SystemExit("remote adapter binding sweep checksum differs")
if binding.get("source_sweep_archive_sha256sums_sha256") != "a07b9ddf29b6b848e1172a85abcbbcd25cc8fa6e0da313e5417305b8da7a43dd":
    raise SystemExit("remote adapter binding archive checksum differs")
if adapter.get("adapter_hash_binding_sha256") != os.environ["EXPECTED_ADAPTER_HASH_BINDING_SHA"]:
    raise SystemExit("remote adapter manifest binding hash differs")
actual_by_arm = {}
for row in adapter.get("checkpoint_files", []):
    arm = f"{row['family']}_s{row['checkpoint']}"
    actual_by_arm.setdefault(arm, {})[row["relative"]] = row["sha256"]
for arm, expected in binding["hashes"].items():
    actual = actual_by_arm.get(arm, {})
    actual = {
        "adapter_model_sha256": actual.get("adapter_model.safetensors"),
        "adapter_config_sha256": actual.get("adapter_config.json"),
        "metrics_sha256": actual.get("metrics.json"),
    }
    if actual != expected:
        raise SystemExit(f"remote adapter manifest hash differs: {arm}")

context = json.loads((root / "context_admission.json").read_text(encoding="utf-8"))
if context.get("status") != "PASS" or context.get("maximum_prompt_tokens") != int(os.environ["EXPECTED_LONGEST_PROMPT_TOKENS"]):
    raise SystemExit("remote context admission is not bound to the expected longest prompt")
if context.get("longest_prompt_task_id") != os.environ["EXPECTED_LONGEST_TASK_ID"]:
    raise SystemExit("remote longest prompt task differs")
if context.get("longest_rendered_prompt_sha256") != os.environ["EXPECTED_LONGEST_RENDERED_SHA"]:
    raise SystemExit("remote longest rendered prompt hash differs")
if context.get("longest_prompt_token_ids_sha256") != os.environ["EXPECTED_LONGEST_TOKEN_IDS_SHA"]:
    raise SystemExit("remote longest prompt token hash differs")
for key, env_name in {
    "config_json_sha256": "EXPECTED_CONFIG_SHA",
    "tokenizer_config_sha256": "EXPECTED_TOKENIZER_CONFIG_SHA",
    "chat_template_sha256": "EXPECTED_CHAT_TEMPLATE_SHA",
}.items():
    if context.get(key) != os.environ[env_name]:
        raise SystemExit(f"remote context admission differs for {key}")
if context.get("model_config_transformers_version") != os.environ["EXPECTED_TRANSFORMERS_VERSION"]:
    raise SystemExit("remote model transformers metadata differs")
c8 = json.loads((root / "c8_admission.json").read_text(encoding="utf-8"))
if (
    c8.get("status") != "PASS"
    or c8.get("server_observed_c8") is not True
    or c8.get("server_metrics_observed") is not True
    or c8.get("all_eight_overlapped") is not True
    or c8.get("client_all_eight_overlapped") is not True
    or c8.get("server_max_requests_running") != 8
    or c8.get("server_max_requests_waiting") != 0
):
    raise SystemExit("remote c8 admission does not contain exact client and server-side evidence")

if any("solution" in path.name.lower() for path in root.rglob("*")):
    raise SystemExit("remote generation root contains a solution-named artifact")
PY

install -m 0444 "$plan" "$staging/frozen/round_a_plan.json"
install -m 0444 "$selector_plan" "$staging/frozen/selector_plan.json"
install -m 0444 "$runner" "$staging/frozen/proposal_runner.py"
install -m 0444 "$scorer" "$staging/frozen/independent_scorer.py"
install -m 0444 "$selector" "$staging/frozen/independent_selector.py"
install -m 0444 "$protocol" "$staging/frozen/protocol.py"
install -m 0444 "$harness" "$staging/frozen/harness.py"
install -m 0444 "$write_builder" "$staging/frozen/write_tool_definition.py"
install -m 0444 "$common_builder" "$staging/frozen/verifier_corpus_definition.py"
install -m 0444 "$challenges" "$staging/frozen/challenges.json"
install -m 0444 "$solutions" "$staging/frozen/solutions.json"
install -m 0444 "$corpus_manifest" "$staging/frozen/corpus_manifest.json"
install -m 0444 "$corpus_checksums" "$staging/frozen/corpus_SHA256SUMS"
install -m 0444 "$validation" "$staging/frozen/validation.jsonl"
install -m 0444 "$production_gate_erratum" "$staging/frozen/seed_erratum.json"
install -m 0444 "$scorer_erratum" "$staging/frozen/scorer_erratum.json"
install -m 0444 "$adapter_hashes" "$staging/frozen/adapter_hash_binding.json"
printf 'solutions are controller-only; this file is never copied to the remote bundle\n' >"$staging/frozen/SOLUTIONS_LOCAL_ONLY.txt"

PYTHONPATH="$repo" python3 "$scorer" \
  --generated-root "$staging/remote" \
  --challenges "$staging/frozen/challenges.json" \
  --solutions "$staging/frozen/solutions.json" \
  --plan "$staging/frozen/round_a_plan.json" \
  --selector-plan "$staging/frozen/selector_plan.json" \
  --validation-jsonl "$staging/frozen/validation.jsonl" \
  --scratch-root "$staging/scratch" \
  --output "$staging/scores/score_report.json" \
  >"$staging/scores/scorer_stdout.json"

PYTHONPATH="$repo" python3 "$selector" \
  --score-report "$staging/scores/score_report.json" \
  --selector-plan "$staging/frozen/selector_plan.json" \
  --expected-selector-plan-sha256 "$expected_selector_plan_sha" \
  --output "$staging/scores/selection.json" \
  >"$staging/scores/selector_stdout.json"

python3 - "$staging/scores/score_report.json" "$staging/scores/selection.json" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys

score, selection = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert score["status"] == "complete"
assert score["summary"] == {
    "arms": 13,
    "requests": 52,
    "tasks": 4,
    "queries": 7,
    "label_safe": True,
}
assert score["audit_metrics"]["protocol"]["status"] == "complete"
assert score["audit_metrics"]["protocol"]["protocol_failures"] == 0
assert score["audit_metrics"]["forbidden_access"]["status"] == "unavailable"
assert score["audit_metrics"]["forbidden_access"]["events"] is None
assert selection["status"] == "complete"
assert selection["stage"] == "round_a"
assert selection["decision"] == "REQUIRE_ROUND_B"
assert selection["promotion"] is False
assert len(selection["selected"]) <= 3
PY

find "$staging" -type f \
  ! -name SHA256SUMS \
  ! -name AUDIT_COMPLETE \
  ! -name LOCAL_COLLECTION_COMPLETE \
  -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do
    sha256sum "$staging/$path" | sed "s#  $staging/#  #"
  done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\nround=round_a\npromotion=false\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive"
manifest_sha=$(sha "$archive/SHA256SUMS")
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\nservice=%s\n' \
  "$(date -u +%FT%TZ)" "$archive" "$manifest_sha" "$service_name" >"$receipt"

audit_utc=$(date -u +%FT%TZ)
ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
  "set -e; test -s '$remote/REMOTE_GENERATION_COMPLETE'; test -s '$remote/SERVER_RESTORED'; test ! -e '$remote/FAILED'; printf 'utc=%s\narchive_manifest_sha256=%s\n' '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
say 'Round-A generation was independently scored, selected, sealed, and archived'
