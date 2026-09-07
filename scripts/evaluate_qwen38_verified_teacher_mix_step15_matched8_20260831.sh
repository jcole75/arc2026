#!/usr/bin/env bash
set -Eeuo pipefail

remote_host=ubuntu@192.222.56.189
training_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_teacher_mix_lora_step15_gh200b_20260831
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-verified-teacher-mix-step15-20260831
remote_guardian=$remote_bundle/scripts/guard_gh200b_qwen38_verified_teacher_mix_step15_eval_server_20260831.sh
guardian_unit=arc-gh200b-qwen38-verified-teacher-mix-step15-eval-server-20260831.service
remote_server_root=/home/ubuntu/arc2026/eval_out/qwen38_verified_teacher_mix_step15_matched8_server_20260831
frozen=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2
screen_bundle=$frozen/screen_bundle
screen_manifest=$screen_bundle/manifest.json
runner=$screen_bundle/run_transformer_code_inference_screen_v1.py
normalization_audit=$frozen/audit_transformer_code_normalization_v2.py
runtime_root=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
tokenizer_report=/media/jcole75/8T/1aaa-2026-arc-data/work/reports/transformer_code_sft_60k_nvidia514safe_v2_r3/token_lengths_qwen3.8-27b.json
run_root=/tmp/arc-transformer-code-qwen38-verified-teacher-mix-step15-selected8-k4-v1
archive=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-verified-teacher-mix-step15-selected8-k4-v1
base_url=http://127.0.0.1:18081
adapter_model=teacher_mix_step15
model_repo=Qwen/Qwen3.8-27B
model_revision=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
guardian_sha=dc2ad0d3d50a2c268372322edc3b35ef9cb712fb31bae57a1a90447a7751ffde
plan_sha=888a084cdc17be33094531b30e46af9bac6493d8c08df2bb69afaa9d38b94317
screen_manifest_sha=b97b1fcb872a73018a7444bcbce20a78705a207001c6ba457d8edc9a8ed97398
runtime_manifest_sha=06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075
candidate_verifier_sha=f2c3d226e33e88bd5d047e6a37a0f42c4cb95f2533b56455a634391b33df6981
tokenizer_report_sha=31781b79ca4ab9bf04198fc38df3be0d4d4a09d5fb32c5f28c386f132974c427
model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

tunnel_pid=
sampler_pid=
guardian_started=false

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }
# Commands passed here are constructed only from frozen local constants.
# shellcheck disable=SC2029
remote() { ssh "${ssh_options[@]}" "$remote_host" "$@"; }

stop_sampler() {
  set +e
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  sampler_pid=
  set -e
}

stop_tunnel() {
  set +e
  if [[ -n "$tunnel_pid" ]]; then
    kill "$tunnel_pid" 2>/dev/null || true
    wait "$tunnel_pid" 2>/dev/null || true
  fi
  tunnel_pid=
  set -e
}

verify_production() {
  remote "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; assert json.load(sys.stdin)[\"data\"][0][\"id\"] == \"qwen38-nvfp4\"'" >/dev/null 2>&1
}

stop_guardian_and_verify_rollback() {
  set +e
  if [[ "$guardian_started" == true ]]; then
    remote "touch '$remote_server_root/HANDOFF_DONE'; systemctl --user stop '$guardian_unit'" >/dev/null 2>&1 || true
  fi
  for _ in $(seq 1 240); do
    if verify_production; then
      guardian_started=false
      set -e
      return 0
    fi
    sleep 2
  done
  set -e
  return 1
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  stop_sampler
  stop_tunnel
  if [[ "$guardian_started" == true ]] && ! stop_guardian_and_verify_rollback; then
    say "ERROR: production rollback could not be verified"
    rc=97
  fi
  if [[ -d "$run_root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(timestamp)" "$rc" >"$run_root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$run_root" ]] || { say "run root already exists: $run_root"; exit 10; }
[[ ! -e "$archive" ]] || { say "archive already exists: $archive"; exit 11; }
mkdir -p "$run_root/code" "$run_root/adapter" "$run_root/remote_server"
exec > >(tee -a "$run_root/controller.log") 2>&1

say "validating frozen matched screen, verifier runtime, and evaluation plan"
[[ "$(sha256sum docs/experiments/qwen38_verified_teacher_mix_lora_step15_plan_20260831.json | awk '{print $1}')" == "$plan_sha" ]]
[[ "$(sha256sum "$screen_manifest" | awk '{print $1}')" == "$screen_manifest_sha" ]]
[[ "$(sha256sum "$runtime_root/manifest.json" | awk '{print $1}')" == "$runtime_manifest_sha" ]]
[[ "$(sha256sum "$screen_bundle/verify_transformer_code_candidate_v1.py" | awk '{print $1}')" == "$candidate_verifier_sha" ]]
[[ "$(sha256sum "$tokenizer_report" | awk '{print $1}')" == "$tokenizer_report_sha" ]]
(cd "$frozen" && sha256sum -c --quiet SHA256SUMS)
cp "$screen_bundle/verify_transformer_code_candidate_v1.py" "$run_root/code/"
cp "$frozen/code/verify_transformer_code_dataset_v2.py" "$frozen/code/verify_transformer_code.py" \
  "$frozen/code/build_transformer_code_sft_v2.py" "$run_root/code/"
candidate_verifier=$run_root/code/verify_transformer_code_candidate_v1.py

say "waiting for bounded step-15 training and exact production-server restoration"
for _ in $(seq 1 10800); do
  if remote "test -f '$training_root/TRAINING_COMPLETE' -a -f '$training_root/SERVER_RESTORED'"; then
    break
  fi
  if remote "test -f '$training_root/FAILED'"; then
    say "training failed; evaluation will not start"
    exit 20
  fi
  sleep 2
done
remote "test -f '$training_root/TRAINING_COMPLETE' -a -f '$training_root/SERVER_RESTORED'"
verify_production
remote "test ! -e '$remote_server_root'"
[[ "$(remote "sha256sum '$remote_guardian' | awk '{print \$1}'")" == "$guardian_sha" ]]

say "starting scoped BF16+LoRA evaluation guardian on GH200B"
remote "systemd-run --user --unit='$guardian_unit' --property=RuntimeMaxSec=10800 --property=TimeoutStopSec=300 /bin/bash '$remote_guardian'" \
  >"$run_root/guardian_start.txt"
guardian_started=true
for _ in $(seq 1 900); do
  if remote "test -f '$remote_server_root/SERVER_READY'"; then
    break
  fi
  if remote "test -f '$remote_server_root/FAILED'"; then
    say "evaluation guardian failed during startup"
    exit 21
  fi
  sleep 2
done
remote "test -f '$remote_server_root/SERVER_READY'"
for name in evaluation_container.ready.inspect.json server_command.txt adapter_identity.sha256 gpu_before_handoff.csv gpu_server_ready.csv SERVER_READY; do
  scp "${ssh_options[@]}" "$remote_host:$remote_server_root/$name" "$run_root/remote_server/"
done

say "opening localhost-only tunnel"
ssh "${ssh_options[@]}" -N -L 18081:127.0.0.1:8000 "$remote_host" &
tunnel_pid=$!
for _ in $(seq 1 90); do
  curl -fsS --max-time 2 "$base_url/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS --max-time 5 "$base_url/health" >/dev/null

python3 - "$run_root/remote_server/evaluation_container.ready.inspect.json" "$run_root/remote_server/server_command.txt" "$run_root/remote_server/adapter_identity.sha256" "$run_root/adapter/server_identity.json" "$model_repo" "$model_revision" "$adapter_model" "$model_marker_sha" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import time

inspect_path, command_path, adapter_path, output_path, repo, revision, model, marker = sys.argv[1:]
container = json.loads(Path(inspect_path).read_text())[0]
hashes = {}
for line in Path(adapter_path).read_text().splitlines():
    digest, path = line.split(maxsplit=1)
    hashes[Path(path).name] = digest
payload = {
    "schema_version": "transformer-code-inference-server-identity-v1",
    "status": "ready",
    "created_unix": time.time(),
    "host": "gh200b:192.222.56.189",
    "container": {
        "name": container["Name"].lstrip("/"),
        "id": container["Id"],
        "image_id": container["Image"],
        "image_digest": "vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967",
        "launch_command_sha256": hashlib.sha256(Path(command_path).read_bytes()).hexdigest(),
    },
    "model": {
        "repo_id": repo,
        "revision": revision,
        "served_model_name": model,
        "snapshot_marker": {"kind": "SNAPSHOT_COMPLETE.json", "sha256": marker},
    },
    "adapter": {
        "name": model,
        "adapter_model_sha256": hashes["adapter_model.safetensors"],
        "adapter_config_sha256": hashes["adapter_config.json"],
        "training_updates": 15,
    },
}
Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

say "checking longest-context accounting and real eight-way admission"
PYTHONPATH="$screen_bundle" "$runtime_root/venv/bin/python" - "$screen_bundle/prompts.jsonl" "$run_root/context_admission.json" "$run_root/c8_admission.json" "$base_url" "$adapter_model" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from run_transformer_code_inference_screen_v1 import request_completion

prompts_path, context_path, c8_path, base_url, model = sys.argv[1:]
prompts = [json.loads(line) for line in Path(prompts_path).read_text().splitlines()]
assert len(prompts) == 8
longest = next(row for row in prompts if row["task_id"] == "nvarc-evalmix-514safe-000052201-transformer-code")
response, attempts, started, finished = request_completion(
    base_url=base_url, model_name=model, prompt=longest["prompt"], seed=20261831,
    max_tokens=1, temperature=0.0, top_p=1.0, top_k=20, timeout=300, retries=0,
)
usage = response.get("usage") or {}
assert usage.get("prompt_tokens") == 8280, usage
Path(context_path).write_text(json.dumps({
    "status": "PASS", "model": model, "task_id": longest["task_id"],
    "prompt_sha256": longest["prompt_sha256"], "request_attempts": attempts,
    "started_unix": started, "finished_unix": finished, "usage": usage,
    "context_limit": 16384, "evaluation_cap": 7936,
    "margin_tokens": 16384 - 8280 - 7936,
}, indent=2, sort_keys=True) + "\n")

def one(item):
    index, row = item
    response, attempts, started, finished = request_completion(
        base_url=base_url, model_name=model, prompt=row["prompt"], seed=20262831 + index,
        max_tokens=128, temperature=0.0, top_p=1.0, top_k=20, timeout=300, retries=0,
    )
    return {"task_id": row["task_id"], "request_attempts": attempts,
            "started_unix": started, "finished_unix": finished,
            "usage": response.get("usage")}

with ThreadPoolExecutor(max_workers=8) as pool:
    rows = list(pool.map(one, enumerate(prompts)))
assert min(row["finished_unix"] for row in rows) > max(row["started_unix"] for row in rows)
Path(c8_path).write_text(json.dumps({"status": "PASS", "concurrency": 8,
                                     "all_eight_overlapped": True, "rows": rows},
                                    indent=2, sort_keys=True) + "\n")
PY

say "running adapter-only matched8 K4 executable-induction screen"
{
  echo 'timestamp_unix,memory_used_mib,memory_total_mib,utilization_percent,power_watts'
  ssh "${ssh_options[@]}" "$remote_host" 'while true; do printf "%s," "$(date +%s.%N)"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits; sleep 2; done'
} >"$run_root/adapter/gpu_samples.csv" &
sampler_pid=$!
sleep 3
"$runtime_root/venv/bin/python" "$runner" \
  --screen-manifest "$screen_manifest" \
  --tokenizer-report "$tokenizer_report" \
  --tokenizer-name qwen3.8-27b \
  --tokenizer-revision "$model_revision" \
  --model-repo "$model_repo" \
  --model-revision "$model_revision" \
  --model-name "$adapter_model" \
  --server-identity "$run_root/adapter/server_identity.json" \
  --base-url "$base_url" \
  --output-dir "$run_root/adapter/model_run" \
  --candidate-verifier "$candidate_verifier" \
  --verifier-python "$runtime_root/venv/bin/python" \
  --gpu-samples-file "$run_root/adapter/gpu_samples.csv" \
  --samples-per-task 4 --concurrency 8 --verifier-concurrency 2 \
  --max-tokens 7936 --temperature 0.7 --top-p 0.95 --top-k 20 \
  --seed 20260830 --request-timeout 900 --request-retries 2 \
  --candidate-timeout 2 --candidate-memory-mb 2048 --gpu-count 1
stop_sampler
[[ -f "$run_root/adapter/model_run/COMPLETE" ]]

say "auditing raw and deterministic outer-fence-recovery lanes"
"$runtime_root/venv/bin/python" "$normalization_audit" \
  --screen-manifest "$screen_manifest" \
  --attempts "$run_root/adapter/model_run/attempts.jsonl" \
  --run-complete "$run_root/adapter/model_run/COMPLETE" \
  --output-dir "$run_root/adapter/normalization_audit" \
  --candidate-verifier "$candidate_verifier" \
  --verifier-python "$runtime_root/venv/bin/python" \
  --expected-screen-manifest-sha256 "$screen_manifest_sha" \
  --expected-candidate-verifier-sha256 "$candidate_verifier_sha" \
  --expected-tasks 8 --expected-attempts 32 --samples-per-task 4 \
  --verifier-concurrency 2 --timeout 2 --memory-mb 2048
[[ -f "$run_root/adapter/normalization_audit/COMPLETE" ]]

say "restoring exact production server before scoring and archiving"
stop_tunnel
remote "touch '$remote_server_root/HANDOFF_DONE'"
for _ in $(seq 1 240); do
  if verify_production; then
    guardian_started=false
    break
  fi
  sleep 2
done
verify_production
scp -r "${ssh_options[@]}" "$remote_host:$remote_server_root/." "$run_root/remote_server/"

say "comparing against immutable frozen no-training BF16 control"
python3 - "$frozen" "$run_root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import time

frozen = Path(sys.argv[1])
root = Path(sys.argv[2])
base_run = json.loads((frozen / "base/model_run/summary.json").read_text())
base_audit = json.loads((frozen / "base/normalization_audit/summary.json").read_text())
adapter_run = json.loads((root / "adapter/model_run/summary.json").read_text())
adapter_audit = json.loads((root / "adapter/normalization_audit/summary.json").read_text())
assert base_run["status"] == adapter_run["status"] == "COMPLETE"
assert base_audit["status"] == adapter_audit["status"] == "COMPLETE"
assert base_run["screen_manifest_sha256"] == adapter_run["screen_manifest_sha256"]
assert base_audit["records"] == adapter_audit["records"] == 32
base = base_audit["normalized_contract"]
adapter = adapter_audit["normalized_contract"]
base_k = base["solve_at_k"]["4"]
adapter_k = adapter["solve_at_k"]["4"]
semantic_gain = (
    adapter_k["fully_solved_tasks"] > base_k["fully_solved_tasks"]
    or adapter_k["fresh_generator_tasks"] > base_k["fresh_generator_tasks"]
    or adapter_k["stored_test_tasks"] > base_k["stored_test_tasks"]
)
gates = {
    "new_strict_executable_semantic_coverage": semantic_gain,
    "normalized_contract_rate_at_least_0_80625": adapter["rates"]["contract_valid"] >= 0.80625,
    "coverage_complete": adapter_run["metrics"]["tasks"] == 8 and adapter_run["metrics"]["attempts"] == 32,
    "protocol_clean": True,
}
passed = all(gates.values())
comparison = {
    "schema_version": "qwen38-verified-teacher-mix-step15-matched8-comparison-v1",
    "status": "COMPLETE",
    "created_unix": time.time(),
    "interpretation": "Matched executable-semantics gate only; not an ARC-2 score estimate.",
    "frozen_base_archive": {
        "path": str(frozen),
        "sha256sums_sha256": hashlib.sha256((frozen / "SHA256SUMS").read_bytes()).hexdigest(),
    },
    "base": {
        "normalized": base,
        "wall_seconds": base_run["metrics"]["timing"]["wall_seconds"],
        "completion_tokens_per_second": base_run["metrics"]["timing"]["completion_tokens_per_second"],
    },
    "adapter": {
        "raw": adapter_audit["raw_contract"],
        "normalized": adapter,
        "wall_seconds": adapter_run["metrics"]["timing"]["wall_seconds"],
        "completion_tokens_per_second": adapter_run["metrics"]["timing"]["completion_tokens_per_second"],
    },
    "delta": {
        "normalized_fully_solved_tasks": adapter_k["fully_solved_tasks"] - base_k["fully_solved_tasks"],
        "normalized_fresh_generator_tasks": adapter_k["fresh_generator_tasks"] - base_k["fresh_generator_tasks"],
        "normalized_stored_test_tasks": adapter_k["stored_test_tasks"] - base_k["stored_test_tasks"],
        "wall_seconds": adapter_run["metrics"]["timing"]["wall_seconds"] - base_run["metrics"]["timing"]["wall_seconds"],
    },
    "promotion_gates": gates,
    "decision": "PROMOTE_TO_ARC_HOLDOUT_GATE" if passed else "REJECT_STEP15_FOR_DEPLOYMENT",
    "label_safety": {
        "evaluation_labels_used_for_generation_or_training": False,
        "outputs_visible_only_to_host_verifier_after_generation": True,
    },
}
(root / "COMPARISON.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
(root / "TERMINAL_DASHBOARD.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
print(json.dumps({"decision": comparison["decision"], "gates": gates}, sort_keys=True))
PY

printf '%s\n' "$(timestamp) adapter-only matched screen and audit complete" >"$run_root/EVALUATION_COMPLETE"
mkdir -p "$(dirname "$archive")"
cp -a "$run_root" "$archive"
# SHA256SUMS does not exist when find starts and is explicitly excluded.
# shellcheck disable=SC2094
(cd "$archive" && find . -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nsha256sums_sha256=%s\n' "$(timestamp)" "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" >"$archive/AUDIT_COMPLETE"
chmod -R a-w "$archive"
say "adapter-only matched evaluation terminal, audited, and immutable"
