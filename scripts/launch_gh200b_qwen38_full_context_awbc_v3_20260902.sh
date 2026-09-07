#!/usr/bin/env bash
set -Eeuo pipefail

# This launcher is intentionally inert until a fresh post-release ownership
# audit supplies all AWBC_PRODUCTION_* values.  It must never be used while the
# GH200 is user-reserved.
: "${AWBC_PRODUCTION_CONTAINER:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_CONTAINER_ID:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_MODEL_ID:?set from a fresh ownership audit}"
: "${AWBC_PRODUCTION_IMAGE_ID:?set from a fresh ownership audit}"
: "${AWBC_OWNERSHIP_RECEIPT_SHA256:?set from a fresh ownership audit}"

bundle=/home/ubuntu/arc2026-staged/qwen38-full-context-awbc-v3-20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_awbc_v3_gh200b_20260902
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
overlay=/home/ubuntu/arc2026-staged/qwen38-write-tool-awbc-v2-20260902/runtime-overlay
tokenizer=$bundle/reference-tokenizer
plan=$bundle/docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json
corpus=$bundle/eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902
contexts=$bundle/eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
trainer=$bundle/scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py
generator=$bundle/scripts/run_qwen38_opencode_full_context_awbc_validation.py
scorer=$bundle/scripts/score_qwen38_opencode_full_context_awbc_validation.py
selector=$bundle/scripts/select_qwen38_opencode_full_context_awbc_v3_checkpoint.py
evaluation=qwen38-full-context-awbc-v3-20260902
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
service_name=arc-gh200b-qwen38-full-context-awbc-v3-20260902.service
ownership_receipt=$bundle/POST_RELEASE_OWNERSHIP.json

expected_plan_sha=7e691e5d77cec9f962adb1bf73f11ddacd77565b09b5feae983301c05099cac9
expected_trainer_sha=f188463ce70d1f5c37a7beeb44c54ea3bffb6310e021074b4f4a1edf286f9bea
expected_generator_sha=fd5c6f06af563181c6135f298ede05534681ab0b49dd2a5e841bf597fd78334d
expected_scorer_sha=6f424f6e7abca606ebc17d45dfb4a34f07486976782e351e2ef69d5ccd432499
expected_selector_sha=813865ba6e9c78e799777c366d5ccd31579345f7a52a5cbeed2a0fdba54873f3
expected_journal_sha=577f138ba7273ed93b1ee2a3e754b6f44f6ffea91f45de440ab524846236a099
expected_protocol_sha=dc686a6d833072c4969c8767d0984ae74255fc2bb9c7297ef3b3652394f4d598
expected_harness_sha=ea75d0c367a48bd4d9978536ccdc9ffb3028960ea7eca56d3b020b4efef27810
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_corpus_sha=d2359f7ea490d2fcff6784cf4803016d9fbeb79b2dd6aaf73842ada6da796d9b
expected_contexts_sha=bcf4ba7cf440f5efbf0bd597cd63a9c0f2713dcb463446733f3a6e87a2760ca8
expected_model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962

production_stopped=false
sampler_pid=
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == "$AWBC_PRODUCTION_MODEL_ID" ]]
}
stop_evaluation() {
  set +e
  if sudo docker inspect "$evaluation" >/dev/null 2>&1; then
    sudo docker stop --timeout 180 "$evaluation" >/dev/null 2>&1 || true
    sudo docker rm "$evaluation" >/dev/null 2>&1 || true
  fi
  set -e
}
restore_production() {
  set +e
  stop_evaluation
  if [[ "$production_stopped" == true ]]; then
    say 'restoring exact preserved production server'
    sudo docker start "$AWBC_PRODUCTION_CONTAINER" >/dev/null
    for _ in $(seq 1 360); do
      if production_ready; then
        metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
        if [[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]; then
          printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\nmodel=%s\n' \
            "$(date -u +%FT%TZ)" "$AWBC_PRODUCTION_CONTAINER" \
            "$AWBC_PRODUCTION_CONTAINER_ID" "$AWBC_PRODUCTION_MODEL_ID" >"$root/SERVER_RESTORED"
          production_stopped=false
          set -e
          return 0
        fi
      fi
      sleep 2
    done
    set -e
    return 1
  fi
  set -e
}
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" >/dev/null 2>&1 || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  restore_production || rc=97
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -d "$bundle" && -x "$python" && -d "$overlay" && -d "$model" ]]
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ "$(sha256sum "$generator" | awk '{print $1}')" == "$expected_generator_sha" ]]
[[ "$(sha256sum "$scorer" | awk '{print $1}')" == "$expected_scorer_sha" ]]
[[ "$(sha256sum "$selector" | awk '{print $1}')" == "$expected_selector_sha" ]]
[[ "$(sha256sum "$bundle/scripts/build_opencode_state_action_journal.py" | awk '{print $1}')" == "$expected_journal_sha" ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == "$expected_protocol_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/opencode_arc_runner.py" | awk '{print $1}')" == "$expected_harness_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$corpus/SHA256SUMS" | awk '{print $1}')" == "$expected_corpus_sha" ]]
[[ "$(sha256sum "$contexts/SHA256SUMS" | awk '{print $1}')" == "$expected_contexts_sha" ]]
[[ "$(sha256sum "$model/SNAPSHOT_COMPLETE.json" | awk '{print $1}')" == "$expected_model_marker_sha" ]]
[[ "$(sha256sum "$ownership_receipt" | awk '{print $1}')" == "$AWBC_OWNERSHIP_RECEIPT_SHA256" ]]
(cd "$corpus" && sha256sum -c --quiet SHA256SUMS)
(cd "$contexts" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(find "$bundle" -type f -iname '*solutions*' -print -quit)" ]]
[[ "$(PYTHONPATH="$overlay" "$python" -c 'import jinja2; print(jinja2.__version__)')" == 3.1.6 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
[[ "$(df --output=avail -B1 "$(dirname "$root")" | tail -1)" -ge 32212254720 ]]
python3 - "$ownership_receipt" "$AWBC_PRODUCTION_CONTAINER" "$AWBC_PRODUCTION_CONTAINER_ID" \
  "$AWBC_PRODUCTION_MODEL_ID" "$AWBC_PRODUCTION_IMAGE_ID" "$service_name" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
container, container_id, model_id, image_id, service_name = sys.argv[2:]
receipt = json.loads(path.read_text(encoding="utf-8"))
assert receipt == {
    "schema_version": "qwen38-awbc-v3-post-release-ownership-v1",
    "user_release_authorized": True,
    "gpu_host": "GH200B",
    "audited_utc": receipt["audited_utc"],
    "production_container": container,
    "production_container_id": container_id,
    "production_model_id": model_id,
    "production_image_id": image_id,
    "requests_running": 0,
    "requests_waiting": 0,
    "sole_active_arc_service": service_name,
}
audited = datetime.fromisoformat(receipt["audited_utc"].replace("Z", "+00:00"))
age = (datetime.now(timezone.utc) - audited).total_seconds()
assert -60 <= age <= 1800, age
PY

mkdir -p "$root/preflight" "$root/arms" "$root/generation" "$root/audits"
cp "$plan" "$0" "$bundle/STAGE_SHA256SUMS" "$ownership_receipt" "$root/"
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/STARTED"

say 'running full corpus and model preflight before GPU handoff'
PYTHONPATH="$overlay:$bundle" "$python" -u "$trainer" \
  --model-path "$model" --tokenizer-path "$tokenizer" --corpus "$corpus" \
  --expected-corpus-manifest-sha256 "$expected_corpus_sha" \
  --tokenization-audit-path "$corpus/action_only_tokenization_audit.json" \
  --expected-tokenization-audit-sha256 752b4fe2a2dedb03b6422e27512f0b9e81b58c02feb8bf98a6bfbc799662da44 \
  --plan-path "$plan" --arm-id fullctx_lr1e6 --learning-rate 1e-6 \
  --output-dir "$root/preflight/not-created" --progress-path "$root/preflight/not-created.json" \
  --preflight-only --trust-remote-code 2>&1 | tee "$root/preflight/trainer.log"
grep -F '"status": "PASS"' "$root/preflight/trainer.log" >/dev/null
grep -F '"longest_tokens": 35957' "$root/preflight/trainer.log" >/dev/null
grep -F '"validation_examples_mounted": 0' "$root/preflight/trainer.log" >/dev/null

say 'replaying exact longest validation context with the pinned tokenizer'
PYTHONPATH="$overlay:$bundle" "$python" - "$plan" "$contexts" "$tokenizer" \
  "$root/preflight/context_admission.json" <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import jinja2
import transformers
from transformers import AutoTokenizer

from scripts import train_qwen38_opencode_full_context_awbc_checkpoint_arm as trainer

plan_path, contexts_root, tokenizer_path, output_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
expected = plan["validation_generation"]["context_admission"]
tokenizer_identity = plan["tokenizer"]["files"]
for name, digest in tokenizer_identity.items():
    actual = hashlib.sha256((tokenizer_path / name).read_bytes()).hexdigest()
    assert actual == digest, (name, actual, digest)
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
contexts = [
    json.loads(line)
    for line in (contexts_root / "contexts.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
observed = {}
for context in contexts:
    task_id = context["metadata"]["task_id"]
    messages = trainer.normalized_messages(context["messages"])
    rendered = tokenizer.apply_chat_template(
        messages,
        tools=context["tools"],
        add_generation_prompt=True,
        enable_thinking=True,
        tokenize=False,
    )
    assert isinstance(rendered, str)
    token_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    observed[task_id] = {
        "prompt_tokens": len(token_ids),
        "rendered_chars": len(rendered),
        "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "token_ids_sha256": hashlib.sha256(
            json.dumps(token_ids, separators=(",", ":")).encode()
        ).hexdigest(),
    }
assert observed == expected["rows"], (observed, expected["rows"])
maximum = max(row["prompt_tokens"] for row in observed.values())
longest = max(observed, key=lambda task_id: observed[task_id]["prompt_tokens"])
assert maximum == expected["maximum_prompt_tokens"]
assert longest == expected["longest_prompt_task_id"]
assert expected["margin_tokens"] == expected["context_size"] - maximum - expected["output_limit"]
assert expected["margin_tokens"] > 0
receipt = {
    "schema_version": expected["schema_version"],
    "status": "PASS",
    "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    "contexts_sha256s_sha256": hashlib.sha256((contexts_root / "SHA256SUMS").read_bytes()).hexdigest(),
    "tokenizer_files": tokenizer_identity,
    "transformers_version": transformers.__version__,
    "jinja2_version": jinja2.__version__,
    "context_size": expected["context_size"],
    "output_limit": expected["output_limit"],
    "maximum_prompt_tokens": maximum,
    "longest_prompt_task_id": longest,
    "margin_tokens": expected["margin_tokens"],
    "rows": observed,
    "generated_action_executed": False,
    "solutions_file_accepted": False,
}
output_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$root/preflight/context_admission.json")" == PASS ]]

[[ "$(sudo docker inspect --format '{{.Id}}' "$AWBC_PRODUCTION_CONTAINER")" == "$AWBC_PRODUCTION_CONTAINER_ID" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$AWBC_PRODUCTION_CONTAINER")" == true ]]
[[ "$(sudo docker inspect --format '{{.Image}}' "$AWBC_PRODUCTION_CONTAINER")" == "$AWBC_PRODUCTION_IMAGE_ID" ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]
sudo docker inspect "$AWBC_PRODUCTION_CONTAINER" | tee "$root/production_container.inspect.json" >/dev/null
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"

say 'stopping only the exact zero-request production container'
sudo docker stop --timeout 180 "$AWBC_PRODUCTION_CONTAINER" >/dev/null
production_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\ncontainer=%s\ncontainer_id=%s\n' "$(date -u +%FT%TZ)" \
  "$AWBC_PRODUCTION_CONTAINER" "$AWBC_PRODUCTION_CONTAINER_ID" >"$root/HANDOFF_READY"

say 'training the single preregistered full-context action-only arm'
PYTHONPATH="$overlay:$bundle" CUDA_VISIBLE_DEVICES=0 \
  timeout --signal=TERM --kill-after=300 10800 "$python" -u "$trainer" \
    --model-path "$model" --tokenizer-path "$tokenizer" --corpus "$corpus" \
    --expected-corpus-manifest-sha256 "$expected_corpus_sha" \
    --tokenization-audit-path "$corpus/action_only_tokenization_audit.json" \
    --expected-tokenization-audit-sha256 752b4fe2a2dedb03b6422e27512f0b9e81b58c02feb8bf98a6bfbc799662da44 \
    --plan-path "$plan" --arm-id fullctx_lr1e6 --learning-rate 1e-6 \
    --output-dir "$root/arms/fullctx_lr1e6" --progress-path "$root/training_progress.json" \
    --trust-remote-code 2>&1 | tee "$root/training.log"
[[ -s "$root/arms/fullctx_lr1e6/COMPLETE" ]]
for update in 2 4 9; do
  [[ -s "$root/arms/fullctx_lr1e6/checkpoint-$update/adapter/adapter_model.safetensors" ]]
done

server=(sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
  -v "$model:/models/Qwen3.8-27B:ro" -v "$root/arms:/models/arms:ro" "$image"
  --model /models/Qwen3.8-27B --dtype bfloat16 --served-model-name qwen38-awbc-base
  --enable-lora --max-lora-rank 4 --max-loras 3 --max-cpu-loras 3
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3 --language-model-only
  --lora-modules
  fullctx_lr1e6_s2=/models/arms/fullctx_lr1e6/checkpoint-2/adapter
  fullctx_lr1e6_s4=/models/arms/fullctx_lr1e6/checkpoint-4/adapter
  fullctx_lr1e6_s9=/models/arms/fullctx_lr1e6/checkpoint-9/adapter)
printf '%q ' "${server[@]}" >"$root/server_command.txt"
printf '\n' >>"$root/server_command.txt"
"${server[@]}" >"$root/server_container.id"
for _ in $(seq 1 600); do
  if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation" 2>/dev/null || true)" != true ]]; then
    sudo docker logs "$evaluation" 2>&1 | tee "$root/server.log" >/dev/null || true
    exit 31
  fi
  if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >"$root/server_models.json"
sudo docker inspect "$evaluation" | tee "$root/server_ready.inspect.json" >/dev/null
python3 - "$plan" "$root" "$expected_model_marker_sha" <<'PY'
from pathlib import Path
import hashlib,json,sys
plan_path = Path(sys.argv[1])
root = Path(sys.argv[2])
marker = sys.argv[3]
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
models={row['id'] for row in json.loads((root/'server_models.json').read_text())['data']}
expected={'qwen38-awbc-base','fullctx_lr1e6_s2','fullctx_lr1e6_s4','fullctx_lr1e6_s9'}
assert models==expected,(models,expected)
entries={'qwen38-awbc-base':{'kind':'base'}}
for update in (2,4,9):
    adapter=root/'arms'/'fullctx_lr1e6'/f'checkpoint-{update}'/'adapter'
    entries[f'fullctx_lr1e6_s{update}']={
        'kind':'adapter','arm_id':'fullctx_lr1e6','update':update,
        'adapter_config_sha256':sha(adapter/'adapter_config.json'),
        'adapter_model_sha256':sha(adapter/'adapter_model.safetensors'),
    }
identity={
    'schema_version':'qwen38-opencode-full-context-awbc-served-model-set-v1',
    'status':'PASS','plan_sha256':sha(plan_path),
    'base_model':{'revision':'1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0','snapshot_marker_sha256':marker},
    'server':{
        'command_sha256':sha(root/'server_command.txt'),
        'container_inspect_sha256':sha(root/'server_ready.inspect.json'),
        'models_response_sha256':sha(root/'server_models.json'),
    },
    'models':entries,
}
(root/'served_model_identity.json').write_text(json.dumps(identity,indent=2,sort_keys=True)+'\n')
PY

say 'requiring real eight-way mixed base and LoRA server admission'
PYTHONPATH="$bundle" python3 - "$plan" "$contexts" "$root/c8_admission.json" <<'PY'
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier, Event, Thread
import sys
import time
from urllib import request

from scripts import run_qwen38_opencode_full_context_awbc_validation as runner

plan_path, contexts_root, output_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
contexts = [
    json.loads(line)
    for line in (contexts_root / "contexts.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
assert len(contexts) == 5
models = [
    "qwen38-awbc-base",
    "fullctx_lr1e6_s2",
    "fullctx_lr1e6_s4",
    "fullctx_lr1e6_s9",
] * 2
barrier = Barrier(8)
metric_stop = Event()
metric_samples = []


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
            metric_samples.append(
                {
                    "unix": time.time(),
                    "requests_running": metric_gauge(text, "vllm:num_requests_running"),
                    "requests_waiting": metric_gauge(text, "vllm:num_requests_waiting"),
                }
            )
        except Exception as exc:  # pragma: no cover - remote telemetry only
            metric_samples.append({"unix": time.time(), "error": type(exc).__name__})
        metric_stop.wait(0.05)


def one(index: int) -> dict[str, object]:
    context = contexts[index % len(contexts)]
    payload = runner.build_request_payload(
        context,
        seed=20990000 + index,
        model_id=models[index],
        sampling={
            **plan["validation_generation"]["sampling"],
            "max_completion_tokens": 128,
        },
    )
    body = runner.encode_request_payload(payload)
    barrier.wait()
    started = time.time()
    req = request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=300) as response:
        response_bytes = response.read()
    parsed = json.loads(response_bytes)
    finished = time.time()
    return {
        "index": index,
        "task_id": context["metadata"]["task_id"],
        "model": models[index],
        "started_unix": started,
        "finished_unix": finished,
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "response_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "response_b64": base64.b64encode(response_bytes).decode("ascii"),
        "usage": parsed.get("usage"),
        "finish_reason": parsed["choices"][0].get("finish_reason"),
        "generated_action_executed": False,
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
assert successful_metrics, "server metrics were never observed"
server_max_running = max(float(row["requests_running"]) for row in successful_metrics)
server_max_waiting = max(float(row["requests_waiting"]) for row in successful_metrics)
assert server_max_running >= 8, (server_max_running, server_max_waiting, metric_samples)
assert {row["model"] for row in rows} == set(models)
receipt = {
    "schema_version": "qwen38-opencode-full-context-awbc-mixed-model-c8-admission-v1",
    "status": "PASS",
    "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    "contexts_sha256s_sha256": hashlib.sha256((contexts_root / "SHA256SUMS").read_bytes()).hexdigest(),
    "concurrency": 8,
    "models": sorted(set(models)),
    "requests_per_model": 2,
    "max_completion_tokens": 128,
    "client_all_eight_overlapped": True,
    "server_metrics_observed": True,
    "server_observed_c8": True,
    "server_max_requests_running": int(server_max_running),
    "server_max_requests_waiting": int(server_max_waiting),
    "metric_samples": metric_samples,
    "rows": rows,
    "generated_action_executed": False,
    "solutions_file_accepted": False,
}
output_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$root/c8_admission.json")" == PASS ]]

(
  while true; do
    printf '%s,' "$(date +%s.%N)"
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits
    sleep 2
  done
) >"$root/gpu_samples.csv" &
sampler_pid=$!

run_generation() {
  local name=$1 model_id=$2
  say "freezing validation responses for $name"
  timeout --signal=TERM --kill-after=60 3000 \
    env PYTHONPATH="$bundle" python3 -u "$generator" \
      --plan-path "$plan" --contexts-root "$contexts" --model-id "$model_id" \
      --model-identity-path "$root/served_model_identity.json" \
      --base-url http://127.0.0.1:8000 --output "$root/generation/$name.json"
}
run_generation base qwen38-awbc-base
run_generation checkpoint-2 fullctx_lr1e6_s2
run_generation checkpoint-4 fullctx_lr1e6_s4
run_generation checkpoint-9 fullctx_lr1e6_s9

kill "$sampler_pid" >/dev/null 2>&1 || true
wait "$sampler_pid" 2>/dev/null || true
sampler_pid=

say 'running demonstration-only host verification after every response is frozen'
for name in base checkpoint-2 checkpoint-4 checkpoint-9; do
  env PYTHONPATH="$bundle" python3 -u "$scorer" \
    --generated "$root/generation/$name.json" --plan-path "$plan" \
    --contexts-root "$contexts" --challenges "$challenges" \
    --scratch-root "$root/verifier-scratch-$name" --output "$root/audits/$name.json" \
    --bwrap-bin /usr/bin/bwrap
done

env PYTHONPATH="$bundle" python3 -u "$selector" \
  --plan-path "$plan" --base-audit "$root/audits/base.json" \
  --arm-output "fullctx_lr1e6=$root/arms/fullctx_lr1e6" \
  --checkpoint-audit "fullctx_lr1e6:2=$root/audits/checkpoint-2.json" \
  --checkpoint-audit "fullctx_lr1e6:4=$root/audits/checkpoint-4.json" \
  --checkpoint-audit "fullctx_lr1e6:9=$root/audits/checkpoint-9.json" \
  --output "$root/selection.json"

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$root/$path" | sed "s#  $root/#  #"; done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\nplan_sha256=%s\n' "$(date -u +%FT%TZ)" \
  "$expected_plan_sha" >"$root/REMOTE_COMPLETE"
trap - EXIT INT TERM HUP
say 'full-context AWBC v3 training and development selection complete; production restored'
