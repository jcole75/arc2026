#!/usr/bin/env bash
set -Eeuo pipefail

# Prepared, fail-closed remote launcher.  This file is intentionally not
# staged or enabled by this preparation task.
bundle=/home/ubuntu/arc2026-staged/qwen38-awbc-checkpoint-selector-round-a-20260902
sweep=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_gh200b_20260902
plan=$bundle/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_plan_20260902.json
selector_plan=$bundle/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_20260902.json
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
corpus_manifest=$bundle/corpus/manifest.json
corpus_checksums=$bundle/corpus/SHA256SUMS
validation=$bundle/corpus/validation.jsonl
production_gate_erratum=$bundle/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_seed_erratum_20260902.json
adapter_hashes=$bundle/docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_adapter_hashes_20260902.json
runner=$bundle/scripts/run_qwen38_native_write_proposal_screen.py
scorer=$bundle/scripts/score_qwen38_awbc_checkpoint_selector_round_a.py
selector=$bundle/scripts/select_qwen38_awbc_checkpoint_selector_round_a.py
protocol=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
harness=$bundle/src/modules/opencode_arc_runner.py
module_init=$bundle/src/modules/__init__.py
arc_parse=$bundle/scripts/arc_eval_parse.py
write_builder=$bundle/scripts/build_opencode_write_tool_awbc_corpus.py
common_builder=$bundle/scripts/build_opencode_verifier_awbc_corpus.py
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
evaluation=qwen38-awbc-checkpoint-selector-round-a-20260902
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
service_name=arc-gh200b-qwen38-awbc-checkpoint-selector-round-a-20260902.service
sweep_service=arc-gh200b-qwen38-write-tool-awbc-v2-sweep-20260902.service
expected_selector_plan_sha=ab144d16456256d5c3a7a333dab969f6afdb1ca20347005dc2df7fb8de664090
expected_plan_sha=a10abd47e48e992897f3694640a089d7dd5c57de0054102f4de1481e17319872
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_validation_sha=b183c68dd7b8a446c99039b5ef83416b99924c49ea1f0d027bd1ce53e369ddaf
expected_corpus_manifest_sha=815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267
expected_manifest_json_sha=815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267
expected_sha256sums_sha=312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be
expected_production_gate_erratum_sha=341ecad4a48d6ffe2d3bb2c6caac41182505c105bef3a02fb6da055f530baa6d
expected_tool_schema_sha=a59cb12c421d388a7269339505f3ff47fa9e69df4766d8abf09365695ec29ef6
expected_sweep_plan_sha=ab4f9344a63a7e34871789d56097457b5c6ae18e6400517d15dd850ee09c1f49
expected_sweep_manifest_sha=312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be
expected_sweep_checksum_sha=5b676ffe1b832297e238a0c47956bfbd54349610608fc3f4077130be6de3c253
expected_model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962
expected_config_sha=191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab
expected_tokenizer_sha=0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3
expected_tokenizer_config_sha=b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27
expected_chat_template_sha=c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041
expected_model_config_transformers_version=5.8.0.dev0
expected_longest_prompt_task_id=97d7923e
expected_longest_prompt_tokens=2236
expected_longest_rendered_prompt_sha=b51a3d878cdb48c37e48f76ffb1936b1bfa2011001f123d85affdfe50125b945
expected_longest_prompt_token_ids_sha=5a7152572803978393d28b792f5e5b3b0ccc8e485892c48b26574a5998ac4b88
expected_adapter_hash_binding_sha=30d22a57b6052b95a3eda1cd9c0c086657913c45850e5bab8d124e5eb23b5d69
hard_deadline_seconds=18000
per_arm_timeout_seconds=1200
# This is the hash of the staged source manifest; it must remain a concrete
# 64-hex binding before any handoff.
expected_stage_manifest_sha=7cc542c46e5dc4bafb383bc2157d079ff6ffe2377472d24f00823be45f50910e

base_arm=base_no_thinking_4k
checkpoint_arms=(
  write_awbc_lr1e6_s4 write_awbc_lr1e6_s8 write_awbc_lr1e6_s16 write_awbc_lr1e6_s32
  write_awbc_lr5e6_s4 write_awbc_lr5e6_s8 write_awbc_lr5e6_s16 write_awbc_lr5e6_s32
  write_awbc_lr2e5_s4 write_awbc_lr2e5_s8 write_awbc_lr2e5_s16 write_awbc_lr2e5_s32
)
all_arms=("$base_arm" "${checkpoint_arms[@]}")
production_stopped=false
sampler_pid=
evaluation_id=
hard_deadline_epoch=0

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
sha() { sha256sum "$1" | awk '{print $1}'; }
check_hard_deadline() {
  [[ "$hard_deadline_epoch" =~ ^[0-9]+$ && "$hard_deadline_epoch" != 0 ]]
  if (( $(date +%s) >= hard_deadline_epoch )); then
    say 'hard generation deadline reached; entering rollback'
    return 124
  fi
}
atomic_receipt() {
  local target=$1
  shift
  local pending="$target.pending"
  printf '%s\n' "$@" >"$pending"
  mv "$pending" "$target"
}
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
      python3 -c 'import json,sys; ids={row["id"] for row in json.load(sys.stdin)["data"]}; raise SystemExit(0 if ids=={"qwen38-nvfp4"} else 1)'
}
metrics_idle() {
  local metrics running waiting sample
  for sample in 1 2; do
    metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
    read -r running waiting < <(
      printf '%s\n' "$metrics" |
        awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}'
    )
    [[ "$running" == 0 && "$waiting" == 0 ]] || return 1
    [[ "$sample" == 2 ]] || sleep 2
  done
}
stop_evaluation() {
  set +e
  if [[ "$evaluation_id" =~ ^[0-9a-f]{64}$ ]] &&
    [[ "$(sudo docker inspect --format '{{.Id}}' "$evaluation" 2>/dev/null || true)" == "$evaluation_id" ]]; then
    sudo docker stop --timeout 180 "$evaluation_id" >/dev/null 2>&1 || true
    sudo docker rm "$evaluation_id" >/dev/null 2>&1 || true
  fi
  set -e
}
restore_production() {
  set +e
  if [[ "$sampler_pid" =~ ^[0-9]+$ ]]; then
    kill "$sampler_pid" >/dev/null 2>&1 || true
    wait "$sampler_pid" 2>/dev/null || true
    sampler_pid=
  fi
  stop_evaluation
  if [[ "$production_stopped" == true ]]; then
    local state
    [[ "$(sudo docker inspect --format '{{.Id}}' "$production" 2>/dev/null || true)" == "$production_id" ]] || {
      set -e
      return 1
    }
    state=$(sudo docker inspect --format '{{.State.Running}}' "$production_id" 2>/dev/null || true)
    if [[ "$state" != true ]]; then
      sudo docker start "$production_id" >/dev/null || { set -e; return 1; }
    fi
    for _ in $(seq 1 360); do
      if production_ready && metrics_idle; then
        atomic_receipt "$root/SERVER_RESTORED" \
          "utc=$(date -u +%FT%TZ)" \
          "container=$production" \
          "container_id=$production_id" \
          "model=qwen38-nvfp4" \
          "requests_running=0" \
          "requests_waiting=0"
        production_stopped=false
        set -e
        return 0
      fi
      sleep 2
    done
    set -e
    return 1
  fi
  set -e
}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  restore_production || rc=97
  if [[ -d "$root" && $rc -ne 0 ]]; then
    atomic_receipt "$root/FAILED" "utc=$(date -u +%FT%TZ)" "rc=$rc"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -f "$bundle/STAGE_SHA256SUMS" ]]
[[ "$expected_stage_manifest_sha" =~ ^[0-9a-f]{64}$ ]]
[[ "$(sha "$bundle/STAGE_SHA256SUMS")" == "$expected_stage_manifest_sha" ]]
if sudo docker inspect "$evaluation" >/dev/null 2>&1; then
  exit 10
fi
mkdir -p "$root"
atomic_receipt "$root/STARTED" \
  "utc=$(date -u +%FT%TZ)" \
  "status=awbc_checkpoint_selector_round_a" \
  "contract=one_seed_13_arms_52_requests"

[[ -f "$plan" && "$(sha "$plan")" == "$expected_plan_sha" ]]
[[ -f "$selector_plan" && "$(sha "$selector_plan")" == "$expected_selector_plan_sha" ]]
[[ -f "$challenges" && "$(sha "$challenges")" == "$expected_challenges_sha" ]]
[[ -f "$corpus_manifest" && "$(sha "$corpus_manifest")" == "$expected_manifest_json_sha" ]]
[[ -f "$corpus_checksums" && "$(sha "$corpus_checksums")" == "$expected_sha256sums_sha" ]]
[[ -f "$validation" && "$(sha "$validation")" == "$expected_validation_sha" ]]
[[ -f "$production_gate_erratum" && "$(sha "$production_gate_erratum")" == "$expected_production_gate_erratum_sha" ]]
[[ -f "$adapter_hashes" && "$(sha "$adapter_hashes")" == "$expected_adapter_hash_binding_sha" ]]
[[ -f "$runner" && -f "$scorer" && -f "$selector" && -f "$protocol" && -f "$harness" && -f "$write_builder" && -f "$common_builder" ]]
[[ -f "$module_init" && -f "$arc_parse" ]]
[[ "$(PYTHONPATH="$bundle" python3 -c 'from scripts.run_qwen38_native_write_proposal_screen import WRITE_TOOL, canonical_sha256; print(canonical_sha256(WRITE_TOOL))')" == "$expected_tool_schema_sha" ]]
[[ "$(sha "$model/SNAPSHOT_COMPLETE.json")" == "$expected_model_marker_sha" ]]
[[ "$(sha "$model/config.json")" == "$expected_config_sha" ]]
[[ "$(sha "$model/tokenizer.json")" == "$expected_tokenizer_sha" ]]
[[ "$(sha "$model/tokenizer_config.json")" == "$expected_tokenizer_config_sha" ]]
[[ "$(sha "$model/chat_template.jinja")" == "$expected_chat_template_sha" ]]
[[ -z "$(find "$bundle" -type f \( -iname '*solution*' -o -iname '*submission*' \) -print -quit)" ]]
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
python3 -m json.tool "$plan" >/dev/null
python3 -m json.tool "$selector_plan" >/dev/null
python3 -m json.tool "$corpus_manifest" >/dev/null
python3 -m json.tool "$production_gate_erratum" >/dev/null
python3 -m json.tool "$adapter_hashes" >/dev/null
python3 - "$corpus_manifest" "$production_gate_erratum" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys

corpus, erratum = (json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:])
action_alignment = corpus.get("action_alignment") or {}
assert action_alignment.get("full_production_context_alignment") is False
assert "verifier journal" in str(action_alignment.get("limitation") or "")
assert erratum.get("scope", {}).get("training_sweep_changed") is False
assert erratum.get("scope", {}).get("checkpoint_selector_round_a_changed") is False
assert erratum.get("scope", {}).get("checkpoint_selector_round_b_changed") is False
assert erratum.get("scope", {}).get("later_production_gate_must_bind_this_erratum") is True
PY

while true; do
  if [[ -e "$sweep/FAILED" ]] && ! systemctl is-active --quiet "$sweep_service"; then
    atomic_receipt "$root/DEPENDENCY_FAILED" \
      "utc=$(date -u +%FT%TZ)" \
      "dependency=$sweep_service"
    exit 20
  fi
  if [[ -s "$sweep/SWEEP_COMPLETE" && -s "$sweep/SERVER_RESTORED" && -s "$sweep/LOCAL_AUDIT_COMPLETE" ]] &&
    ! systemctl is-active --quiet "$sweep_service"; then
    break
  fi
  say 'waiting for the AWBC training sweep terminal markers and inactive service'
  sleep 30
done
(cd "$sweep" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha "$sweep/SHA256SUMS")" == "$expected_sweep_checksum_sha" ]]
[[ -f "$sweep/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_20260902.json" ]]
[[ "$(sha "$sweep/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_20260902.json")" == "$expected_sweep_plan_sha" ]]
grep -Fxq "corpus_manifest_sha256=$expected_sweep_manifest_sha" "$sweep/SWEEP_COMPLETE"
python3 - "$sweep/SWEEP_SUMMARY.json" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary.get("status") == "complete"
assert summary.get("arms") == 3
assert summary.get("checkpoints") == 12
assert summary.get("promotion") is False
assert summary.get("decision") == "REQUIRE_FRESH_NATIVE_WRITE_GENERATION_GATE"
PY

# The dependency sweep may run for hours, so the Round-A deadline starts only
# once the terminal sweep, source hashes, and selector preflight are complete.
# The deadline covers handoff, all thirteen bounded arms, and rollback.
hard_deadline_epoch=$(( $(date +%s) + hard_deadline_seconds ))
atomic_receipt "$root/STARTED" \
  "utc=$(date -u +%FT%TZ)" \
  "status=awbc_checkpoint_selector_round_a" \
  "contract=one_seed_13_arms_52_requests" \
  "hard_deadline_seconds=$hard_deadline_seconds"

mkdir -p "$root/preflight"
cp "$plan" "$selector_plan" "$runner" "$scorer" "$selector" "$protocol" "$harness" \
  "$module_init" "$arc_parse" "$write_builder" "$common_builder" "$bundle/STAGE_SHA256SUMS" "$root/"
cp "$challenges" "$validation" "$root/"
mkdir -p "$root/corpus" "$root/docs/experiments"
cp "$corpus_manifest" "$root/corpus/manifest.json"
cp "$corpus_checksums" "$root/corpus/SHA256SUMS"
cp "$production_gate_erratum" "$root/docs/experiments/"
cp "$adapter_hashes" "$root/adapter_hash_binding.json"
cp "$adapter_hashes" "$root/docs/experiments/"

python3 - "$sweep" "$root/ADAPTER_MANIFEST.json" "$plan" "$adapter_hashes" <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

sweep, output, plan_path, binding_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
binding = json.loads(binding_path.read_text(encoding="utf-8"))
families = list(plan["training_sweep"]["required_learning_rate_arms"])
steps = [int(step) for step in plan["training_sweep"]["required_checkpoints"]]
rows = []
for family in families:
    for step in steps:
        checkpoint = sweep / "arms" / family / f"checkpoint-{step}"
        adapter = checkpoint / "adapter"
        for relative in ("adapter_model.safetensors", "adapter_config.json", "metrics.json"):
            path = adapter / relative if relative != "metrics.json" else checkpoint / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise SystemExit(f"missing checkpoint artifact: {path}")
            rows.append({
                "family": family,
                "checkpoint": step,
                "path": str(path),
                "relative": relative,
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
if len(rows) != 36 or len([row for row in rows if row["relative"].startswith("adapter_")]) != 24:
    raise SystemExit("checkpoint adapter grid is incomplete")
if binding.get("status") != "terminal_audit_bound" or binding.get("count") != 12:
    raise SystemExit("terminal adapter hash binding is incomplete")
if binding.get("source_sweep_plan_sha256") != plan["training_sweep"]["required_sweep_plan_sha256"]:
    raise SystemExit("terminal adapter hash binding sweep plan differs")
if binding.get("source_sweep_remote_sha256sums_sha256") != plan["training_sweep"]["required_sweep_checksum_manifest_sha256"]:
    raise SystemExit("terminal adapter hash binding sweep checksum differs")
by_arm = {}
for row in rows:
    key = f"{row['family']}_s{row['checkpoint']}"
    by_arm.setdefault(key, {})[row["relative"]] = row["sha256"]
for key, expected in binding.get("hashes", {}).items():
    actual = by_arm.get(key, {})
    actual = {
        "adapter_model_sha256": actual.get("adapter_model.safetensors"),
        "adapter_config_sha256": actual.get("adapter_config.json"),
        "metrics_sha256": actual.get("metrics.json"),
    }
    if actual != expected:
        raise SystemExit(f"terminal adapter hash mismatch: {key}")
if set(by_arm) != set(binding.get("hashes", {})):
    raise SystemExit("terminal adapter hash binding arm set differs")
output.write_text(json.dumps({
    "schema_version": "qwen38-awbc-checkpoint-selector-adapter-manifest-v1",
    "status": "complete",
    "source_sweep": str(sweep),
    "sweep_plan_sha256": plan["training_sweep"]["required_sweep_plan_sha256"],
    "sweep_manifest_sha256": plan["training_sweep"]["required_corpus_manifest_sha256"],
    "sweep_checksum_manifest_sha256": plan["training_sweep"]["required_sweep_checksum_manifest_sha256"],
    "sha256sums_sha256": plan["training_sweep"]["required_sweep_checksum_manifest_sha256"],
    "source_sweep_archive_sha256sums_sha256": binding["source_sweep_archive_sha256sums_sha256"],
    "adapter_hash_binding_sha256": hashlib.sha256(binding_path.read_bytes()).hexdigest(),
    "corpus_manifest_json_sha256": plan["training_sweep"]["required_corpus_data_manifest_sha256"],
    "corpus_data_manifest_sha256": plan["training_sweep"]["required_corpus_data_manifest_sha256"],
    "families": families,
    "checkpoints": steps,
    "adapter_files": [row for row in rows if row["relative"].startswith("adapter_")],
    "checkpoint_files": rows,
}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
[[ "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["adapter_files"]))' "$root/ADAPTER_MANIFEST.json")" == 24 ]]
atomic_receipt "$root/ADAPTERS_BOUND" \
  "utc=$(date -u +%FT%TZ)" \
  "adapter_manifest_sha256=$(sha "$root/ADAPTER_MANIFEST.json")" \
  "adapter_hash_binding_sha256=$expected_adapter_hash_binding_sha" \
  "source_sweep_sha256=$expected_sweep_manifest_sha" \
  "source_sweep_checksum_manifest_sha256=$expected_sweep_checksum_sha" \
  "source_corpus_manifest_json_sha256=$expected_corpus_manifest_sha" \
  "source_corpus_data_manifest_sha256=$expected_corpus_manifest_sha"

sudo docker run --rm -i --network none --user "$(id -u):$(id -g)" --entrypoint python3 \
  -e PYTHONPATH=/bundle \
  -e EXPECTED_CONFIG_SHA="$expected_config_sha" \
  -e EXPECTED_TOKENIZER_SHA="$expected_tokenizer_sha" \
  -e EXPECTED_TOKENIZER_CONFIG_SHA="$expected_tokenizer_config_sha" \
  -e EXPECTED_CHAT_TEMPLATE_SHA="$expected_chat_template_sha" \
  -e EXPECTED_TRANSFORMERS_VERSION="$expected_model_config_transformers_version" \
  -e EXPECTED_LONGEST_TASK_ID="$expected_longest_prompt_task_id" \
  -e EXPECTED_LONGEST_PROMPT_TOKENS="$expected_longest_prompt_tokens" \
  -e EXPECTED_LONGEST_RENDERED_SHA="$expected_longest_rendered_prompt_sha" \
  -e EXPECTED_LONGEST_TOKEN_IDS_SHA="$expected_longest_prompt_token_ids_sha" \
  -v "$model:/models/Qwen3.8-27B:ro" \
  -v "$bundle:/bundle:ro" \
  -v "$root:/output" \
  "$image" - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import transformers
from transformers import AutoTokenizer
from scripts import run_qwen38_native_write_proposal_screen as runner

bundle = Path("/bundle")
model = Path("/models/Qwen3.8-27B")
challenges = json.loads((bundle / "data/arc-agi-2_evaluation_challenges.json").read_text())
task_ids = ["16de56c4", "20270e3b", "4c3d4a41", "97d7923e"]
tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
config_bytes = (model / "config.json").read_bytes()
tokenizer_config_bytes = (model / "tokenizer_config.json").read_bytes()
assert hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest() == os.environ["EXPECTED_TOKENIZER_SHA"]
assert hashlib.sha256(config_bytes).hexdigest() == os.environ["EXPECTED_CONFIG_SHA"]
assert hashlib.sha256(tokenizer_config_bytes).hexdigest() == os.environ["EXPECTED_TOKENIZER_CONFIG_SHA"]
assert hashlib.sha256((model / "chat_template.jinja").read_bytes()).hexdigest() == os.environ["EXPECTED_CHAT_TEMPLATE_SHA"]
config = json.loads(config_bytes)
assert config.get("transformers_version") == os.environ["EXPECTED_TRANSFORMERS_VERSION"]
expected = {
    "16de56c4": {
        "prompt_tokens": 2208,
        "rendered_prompt_sha256": "56282ad084422d8c4fb259efc7a7859904451f598cb373f38231523ccf527b7b",
        "prompt_token_ids_sha256": "136732cc46c693acab93cce527d503b97b1037f30e127ecd99191319911f155f",
    },
    "20270e3b": {
        "prompt_tokens": 1557,
        "rendered_prompt_sha256": "971aff625753a613b4c35c3c33ac32a222bc7dbb4f0bbd450a3ab895a76e96c4",
        "prompt_token_ids_sha256": "773bacfab5b6b901031e6347d771ae42fe49b50bbd3bf5d806a9ebaa155a307a",
    },
    "4c3d4a41": {
        "prompt_tokens": 1891,
        "rendered_prompt_sha256": "5d8411628676f2352db715a2b3654f91ee62b21ee8baeff5882d0328f2be8c68",
        "prompt_token_ids_sha256": "62e966d99525969bc99e67fa1cb153e99f9a600843e29563d382a175ece99060",
    },
    "97d7923e": {
        "prompt_tokens": 2236,
        "rendered_prompt_sha256": "b51a3d878cdb48c37e48f76ffb1936b1bfa2011001f123d85affdfe50125b945",
        "prompt_token_ids_sha256": "5a7152572803978393d28b792f5e5b3b0ccc8e485892c48b26574a5998ac4b88",
    },
}
rows = {}
for task_id in task_ids:
    messages = runner.messages_for(challenges[task_id])
    rendered = tok.apply_chat_template(
        messages,
        tools=[runner.WRITE_TOOL],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    assert isinstance(rendered, str)
    input_ids = tok(rendered, add_special_tokens=False)["input_ids"]
    row = {
        "prompt_tokens": len(input_ids),
        "rendered_chars": len(rendered),
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "prompt_token_ids_sha256": hashlib.sha256(json.dumps(input_ids, separators=(",", ":")).encode()).hexdigest(),
    }
    assert row["prompt_tokens"] == expected[task_id]["prompt_tokens"]
    assert row["rendered_prompt_sha256"] == expected[task_id]["rendered_prompt_sha256"]
    assert row["prompt_token_ids_sha256"] == expected[task_id]["prompt_token_ids_sha256"]
    rows[task_id] = row
maximum_tokens = max(row["prompt_tokens"] for row in rows.values())
longest_task_id = os.environ["EXPECTED_LONGEST_TASK_ID"]
assert longest_task_id in expected
assert maximum_tokens == int(os.environ["EXPECTED_LONGEST_PROMPT_TOKENS"])
assert expected[longest_task_id]["rendered_prompt_sha256"] == os.environ["EXPECTED_LONGEST_RENDERED_SHA"]
assert expected[longest_task_id]["prompt_token_ids_sha256"] == os.environ["EXPECTED_LONGEST_TOKEN_IDS_SHA"]
assert maximum_tokens + 4096 <= 16384, (maximum_tokens, 4096)
Path("/output/context_admission.json").write_text(json.dumps({
    "status": "PASS",
    "task_ids": task_ids,
    "prompt_tokens": {task_id: row["prompt_tokens"] for task_id, row in rows.items()},
    "rendered_prompt_sha256": {task_id: row["rendered_prompt_sha256"] for task_id, row in rows.items()},
    "prompt_token_ids_sha256": {task_id: row["prompt_token_ids_sha256"] for task_id, row in rows.items()},
    "maximum_prompt_tokens": maximum_tokens,
    "longest_prompt_task_id": longest_task_id,
    "longest_rendered_prompt_sha256": expected[longest_task_id]["rendered_prompt_sha256"],
    "longest_prompt_token_ids_sha256": expected[longest_task_id]["prompt_token_ids_sha256"],
    "output_limit": 4096,
    "context_size": 16384,
    "margin_tokens": 16384 - maximum_tokens - 4096,
    "config_json_sha256": os.environ["EXPECTED_CONFIG_SHA"],
    "tokenizer_sha256": os.environ["EXPECTED_TOKENIZER_SHA"],
    "tokenizer_config_sha256": os.environ["EXPECTED_TOKENIZER_CONFIG_SHA"],
    "chat_template_sha256": os.environ["EXPECTED_CHAT_TEMPLATE_SHA"],
    "model_config_transformers_version": os.environ["EXPECTED_TRANSFORMERS_VERSION"],
    "transformers_runtime_version": transformers.__version__,
    "tool_schema_sha256": runner.canonical_sha256(runner.WRITE_TOOL),
}, indent=2, sort_keys=True) + "\n")
PY
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$root/context_admission.json")" == PASS ]]

[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics_idle
mapfile -t active_arc < <(
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3=="active" || $3=="activating" {print $1}'
)
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]
[[ -z "$(sudo docker ps --format '{{.Names}}' | awk -v p="$production" -v e="$evaluation" '$0!=p && $0!=e {print}')" ]]

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
sudo docker inspect "$production" | tee "$root/production_container.inspect.json" >/dev/null
say 'stopping exact zero-request production container'
production_stopped=true
sudo docker stop --timeout 180 "$production" >/dev/null
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
atomic_receipt "$root/HANDOFF_READY" \
  "utc=$(date -u +%FT%TZ)" \
  "production=$production" \
  "production_id=$production_id" \
  "requests_running=0" \
  "requests_waiting=0"

server=(sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
  -v "$model:/models/Qwen3.8-27B:ro"
  -v "$sweep:/models/sweep:ro"
  "$image"
  --model /models/Qwen3.8-27B
  --dtype bfloat16
  --served-model-name qwen38-awbc-base
  --enable-lora --max-lora-rank 8 --max-loras 8 --max-cpu-loras 12
  --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3 --language-model-only --lora-modules)
for arm in "${checkpoint_arms[@]}"; do
  family=$(python3 - "$arm" <<'PY'
import sys
arm = sys.argv[1]
print(arm.rsplit("_s", 1)[0])
PY
)
  step=$(python3 - "$arm" <<'PY'
import sys
print(sys.argv[1].rsplit("_s", 1)[1])
PY
)
  server+=("qwen38-awbc-$arm=/models/sweep/arms/$family/checkpoint-$step/adapter")
done
printf '%q ' "${server[@]}" >"$root/server_command.txt"
printf '\n' >>"$root/server_command.txt"
evaluation_id=$("${server[@]}")
[[ "$evaluation_id" =~ ^[0-9a-f]{64}$ ]]
printf '%s\n' "$evaluation_id" >"$root/server_container.id"
[[ "$(sudo docker inspect --format '{{.Id}}' "$evaluation" 2>/dev/null || true)" == "$evaluation_id" ]]
for _ in $(seq 1 600); do
  if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation_id" 2>/dev/null || true)" != true ]]; then
    sudo docker logs "$evaluation_id" 2>&1 | tee "$root/server.log" >/dev/null || true
    exit 31
  fi
  if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >"$root/server_models.json"
    if python3 - "$root/server_models.json" <<'PY'
import json, sys
models = {row["id"] for row in json.load(open(sys.argv[1]))["data"]}
expected = {"qwen38-awbc-base"} | {
    f"qwen38-awbc-{arm}"
    for arm in (
        "write_awbc_lr1e6_s4", "write_awbc_lr1e6_s8", "write_awbc_lr1e6_s16", "write_awbc_lr1e6_s32",
        "write_awbc_lr5e6_s4", "write_awbc_lr5e6_s8", "write_awbc_lr5e6_s16", "write_awbc_lr5e6_s32",
        "write_awbc_lr2e5_s4", "write_awbc_lr2e5_s8", "write_awbc_lr2e5_s16", "write_awbc_lr2e5_s32",
    )
}
assert expected <= models, expected - models
PY
    then break
    fi
  fi
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >"$root/server_models.json"
sudo docker inspect "$evaluation" | tee "$root/server_ready.inspect.json" >/dev/null
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_server_ready.csv"

PYTHONPATH="$bundle" python3 - "$challenges" "$root/c8_admission.json" <<'PY'
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Thread
from urllib import request
import hashlib
import json
import sys
import time

from scripts import run_qwen38_native_write_proposal_screen as runner

challenges = json.loads(Path(sys.argv[1]).read_text())
task_ids = ["16de56c4", "20270e3b", "4c3d4a41", "97d7923e"]
models = [
    "qwen38-awbc-base", "qwen38-awbc-write_awbc_lr1e6_s4",
    "qwen38-awbc-write_awbc_lr5e6_s4", "qwen38-awbc-write_awbc_lr2e5_s4",
    "qwen38-awbc-base", "qwen38-awbc-write_awbc_lr1e6_s8",
    "qwen38-awbc-write_awbc_lr5e6_s8", "qwen38-awbc-write_awbc_lr2e5_s8",
]
barrier = Barrier(8)
metric_stop = Event()
metric_samples: list[dict[str, object]] = []

def metric_gauge(text: str, prefix: str) -> float:
    values = []
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(prefix):
            continue
        try:
            values.append(float(line.rsplit(maxsplit=1)[-1]))
        except (IndexError, ValueError):
            continue
    return sum(values)

def poll_metrics() -> None:
    while not metric_stop.is_set():
        try:
            with request.urlopen("http://127.0.0.1:8000/metrics", timeout=2) as response:
                text = response.read().decode("utf-8")
            metric_samples.append({
                "utc_unix": time.time(),
                "requests_running": metric_gauge(text, "vllm:num_requests_running"),
                "requests_waiting": metric_gauge(text, "vllm:num_requests_waiting"),
            })
        except Exception as exc:  # pragma: no cover - remote admission telemetry
            metric_samples.append({"utc_unix": time.time(), "error": type(exc).__name__})
        metric_stop.wait(0.05)

def one(index: int) -> dict[str, object]:
    task_id = task_ids[index % len(task_ids)]
    body = {
        "model": models[index],
        "messages": runner.messages_for(challenges[task_id]),
        "tools": [runner.WRITE_TOOL],
        "tool_choice": "auto",
        "max_tokens": 32,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 20260902,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    barrier.wait()
    started = time.time()
    req = request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=300) as response:
        response_bytes = response.read()
    parsed = json.loads(response_bytes)
    finished = time.time()
    return {
        "index": index,
        "task_id": task_id,
        "model": models[index],
        "started_unix": started,
        "finished_unix": finished,
        "request_sha256": hashlib.sha256(encoded).hexdigest(),
        "response_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "response_b64": base64.b64encode(response_bytes).decode("ascii"),
        "usage": parsed.get("usage"),
        "finish_reason": parsed["choices"][0].get("finish_reason"),
    }

poller = Thread(target=poll_metrics, name="vllm-metrics-poller", daemon=True)
poller.start()
try:
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(one, range(8)))
finally:
    metric_stop.set()
    poller.join(timeout=5)
assert min(row["finished_unix"] for row in rows) > max(row["started_unix"] for row in rows)
successful_metrics = [row for row in metric_samples if "requests_running" in row]
assert successful_metrics, "server-side vLLM metrics were never observed"
server_max_running = max(float(row["requests_running"]) for row in successful_metrics)
server_max_waiting = max(float(row["requests_waiting"]) for row in successful_metrics)
assert server_max_running >= 8, (server_max_running, server_max_waiting, metric_samples)
Path(sys.argv[2]).write_text(json.dumps({
    "status": "PASS",
    "concurrency": 8,
    "all_eight_overlapped": True,
    "client_all_eight_overlapped": True,
    "server_metrics_observed": True,
    "server_observed_c8": True,
    "server_max_requests_running": int(server_max_running),
    "server_max_requests_waiting": int(server_max_waiting),
    "server_metrics_samples": metric_samples,
    "admission_evidence": "Client completion intervals and server-side vLLM gauges both passed; this is real server c8 evidence, not client overlap alone.",
    "label_safe_messages": True,
    "rows": rows,
}, indent=2, sort_keys=True) + "\n")
PY

(
  while true; do
    printf '%s,' "$(date +%s.%N)"
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits
    sleep 2
  done
) >"$root/gpu_samples.csv" &
sampler_pid=$!

record_progress() {
  local arm=$1 arm_root=$2
  python3 - "$root/progress.jsonl" "$arm" "$arm_root/proposals.json" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

progress, arm, generated_path = map(Path, sys.argv[1:])
generated = json.loads(generated_path.read_text())
records = generated.get("records") or []
with progress.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": str(arm),
        "status": generated.get("status"),
        "requests": len(records),
        "request_errors": sum(bool(row.get("request_error")) for row in records),
        "native_write_valid": sum(bool((row.get("native_write") or {}).get("valid")) for row in records),
        "completion_tokens": sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in records),
    }, sort_keys=True) + "\n")
PY
}

run_arm() {
  local arm=$1 model_id=$2 arm_root="$root/generation_$1"
  check_hard_deadline
  local now remaining arm_timeout
  now=$(date +%s)
  remaining=$((hard_deadline_epoch - now))
  # Keep a small termination allowance inside the hard deadline so timeout's
  # kill-after path cannot run beyond it.  Earlier arms retain the declared
  # 1200-second budget; only the final arm is shortened if necessary.
  arm_timeout=$per_arm_timeout_seconds
  if (( remaining <= arm_timeout + 5 )); then
    arm_timeout=$((remaining - 5))
  fi
  (( arm_timeout > 0 ))
  [[ ! -e "$arm_root" ]]
  mkdir -p "$arm_root"
  say "generating native write proposals for $arm"
  timeout --signal=TERM --kill-after=5 "${arm_timeout}s" \
    env PYTHONPATH="$bundle" python3 -u "$runner" \
      --challenges "$challenges" \
      --task-ids 16de56c4,20270e3b,4c3d4a41,97d7923e \
      --base-url http://127.0.0.1:8000 \
      --model-id "$model_id" \
      --seeds 20260902 \
      --output "$arm_root/proposals.json" \
      --plan-sha256 "$expected_plan_sha" \
      --validation-jsonl-sha256 "$expected_validation_sha" \
      --concurrency 4 \
      --max-tokens 4096 \
      --temperature 0.7 \
      --top-p 0.95 \
      --top-k 20 \
      --request-timeout 900 \
      --request-attempts 1 \
      >"$arm_root/run.log" 2>&1
  check_hard_deadline
  [[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$arm_root/proposals.json")" == complete ]]
  [[ "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["records"]))' "$arm_root/proposals.json")" == 4 ]]
  record_progress "$arm" "$arm_root"
}

for arm in "${all_arms[@]}"; do
  model_id="qwen38-awbc-$arm"
  if [[ "$arm" == "$base_arm" ]]; then
    model_id=qwen38-awbc-base
  fi
  run_arm "$arm" "$model_id"
done

check_hard_deadline
kill "$sampler_pid" >/dev/null 2>&1 || true
wait "$sampler_pid" 2>/dev/null || true
sampler_pid=
for arm in "${all_arms[@]}"; do
  [[ -s "$root/generation_$arm/proposals.json" ]]
done
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production

find "$root" -type f \
  ! -name SHA256SUMS \
  ! -name REMOTE_GENERATION_COMPLETE \
  ! -name SERVER_RESTORED \
  ! -name LOCAL_AUDIT_COMPLETE \
  ! -name FAILED \
  -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do
    sha256sum "$root/$path" | sed "s#  $root/#  #"
  done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
atomic_receipt "$root/REMOTE_GENERATION_COMPLETE" \
  "utc=$(date -u +%FT%TZ)" \
  "status=complete" \
  "arms=13" \
  "requests=52" \
  "tasks_per_arm=4" \
  "solutions_sent_to_model=false" \
  "test_inputs_sent_to_model=false"
trap - EXIT INT TERM HUP
say 'AWBC checkpoint-selector Round-A generation complete; production restored'
