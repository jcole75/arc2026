#!/usr/bin/env bash
set -Eeuo pipefail

# Run the prepared v25 bundle on four L4s.  The model is fetched directly on
# the rented host from the pinned URL; this script never copies model weights
# from the workstation.
readonly bundle=${V25_VAST_BUNDLE:?V25_VAST_BUNDLE is required}
readonly root_base=${V25_VAST_ROOT:?V25_VAST_ROOT is required}
root=$root_base
if [[ -f "$root_base/ASSET_SETUP_COMPLETE" && ! -e "$root_base/TERMINAL.rc" ]]; then
  root="$root_base/run"
fi
readonly repo=$bundle
readonly runtime_assets=${V25_VAST_RUNTIME:-$bundle/runtime}
readonly challenges="$bundle/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
readonly panel="$bundle/panel.json"
readonly empty_submission="$bundle/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json"
readonly opencode_asset="$bundle/runtime/opencode"
readonly bwrap_asset="$bundle/runtime/bwrap"
readonly source_archive="$bundle/runtime/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz"
readonly source_root=/workspace/llama.cpp-fe8156f78
readonly build_root="$source_root/build-cuda-sm89-allquants"
readonly proot_asset="$bundle/runtime/proot"
readonly proot_hardening_receipt="$bundle/eval_out/opencode_proot_hardening_receipt_20260907.json"
readonly proot_native_probe="$bundle/eval_out/opencode_proot_native_tools_probe_20260907.json"
readonly prebuilt_runtime_hashes="$bundle/eval_out/opencode_v25_prebuilt_runtime_hashes.sh"
readonly fallback_script="$repo/scripts/run_nvarc_opencode_fallback.py"
readonly prompt_only_receipt="$bundle/eval_out/opencode_v25_prompt_only_runtime_receipt_20260907.json"
llama_server="$runtime_assets/llama-server"
if [[ ! -x "$llama_server" && -x "$runtime_assets/bin/llama-server" ]]; then
  llama_server="$runtime_assets/bin/llama-server"
fi
runtime_assets_dir=""
if [[ -x "$llama_server" ]]; then
  if [[ "$llama_server" == "$runtime_assets/bin/llama-server" ]]; then
    runtime_assets_dir="$runtime_assets/bin"
  else
    runtime_assets_dir="$runtime_assets"
  fi
fi
llama_library_path="$runtime_assets"
[[ -d "$runtime_assets/lib" ]] && llama_library_path="$runtime_assets/lib:$runtime_assets"
readonly model=/workspace/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly model_url=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/f4480441d4fb4fe2e283c5d1e05d230195afd939/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly model_sha=bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
readonly model_bytes=17923394624
readonly model_id=qwen38-q4-v25-execution-fix
readonly total_wall_seconds=1500
readonly startup_timeout_seconds=300
readonly cleanup_budget_seconds=60

server_pids=()
telemetry_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

[[ -r "$prebuilt_runtime_hashes" ]] || {
  echo "missing generated prebuilt runtime hash manifest: $prebuilt_runtime_hashes" >&2
  exit 13
}
# shellcheck source=/dev/null
source "$prebuilt_runtime_hashes"
readonly proot_sha="$prebuilt_proot_sha"

verify_bundle_assets() {
  sha256sum -c --quiet "$bundle/SHA256SUMS"
  [[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
  [[ "$(sha256sum "$opencode_asset" | awk '{print $1}')" == "$prebuilt_opencode_sha" ]]
  [[ "$(sha256sum "$bwrap_asset" | awk '{print $1}')" == "$prebuilt_bwrap_sha" ]]
  [[ "$(sha256sum "$proot_asset" | awk '{print $1}')" == "$prebuilt_proot_sha" ]]

  if [[ -x "$llama_server" ]]; then
    local i asset path actual
    for i in "${!prebuilt_llama_assets[@]}"; do
      asset="${prebuilt_llama_assets[$i]}"
      path="$runtime_assets_dir/$asset"
      [[ -f "$path" ]] || {
        echo "missing prebuilt llama asset: $path" >&2
        return 14
      }
      actual=$(sha256sum "$path" | awk '{print $1}')
      [[ "$actual" == "${prebuilt_llama_asset_shas[$i]}" ]] || {
        echo "prebuilt llama asset SHA mismatch: $path expected=${prebuilt_llama_asset_shas[$i]} actual=$actual" >&2
        return 15
      }
    done
  fi
}

build_fallback_args() {
  local output_path=$1
  local records_path=$2
  local scratch_root=$3
  local deadline_seconds=$4
  local sandbox_python_bin=$5
  fallback_args=(
    --challenges "$challenges"
    --nvarc-submission "$empty_submission"
    --output "$output_path"
    --records-output "$records_path"
    --scratch-root "$scratch_root"
    --base-urls "http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"
    --model-id "$model_id"
    --opencode-variant xhigh
    --context-size 65536
    --output-limit 32768
    --stage-timeout 1200
    --precommit-timeout 1
    --recovery-timeout 1
    --final-candidate-timeout 1
    --reconcile-output-limit 12288
    --reconcile-timeout 900
    --precommit-reasoning-budget 0
    --precommit-output-limit 1
    --direct-output-limit 8192
    --direct-candidate-output-limit 12288
    --final-candidate-reasoning-budget 2048
    --concurrency 4
    --airv-mode single
    --job-order visible-sjf
    --deadline-seconds "$deadline_seconds"
    --final-buffer-seconds 60
    --allowed-task-ids 16de56c4,221dfab4,247ef758,4a21e3da
    --opencode-bin "$opencode_asset"
    --bwrap-bin "$root/bwrap"
    --proot-bin "$root/proot"
    --proot-lib-dir "$runtime_assets"
    --sandbox-python-bin "$sandbox_python_bin"
    --no-precommit-format-repair
    --proot-allow-bash
    --opencode-sandbox
    --sandbox-network-mode proot
  )
}

verify_fallback_cli_contract() {
  local python_bin=$1
  build_fallback_args "$repo/.v25-preflight-submission.json" \
    "$repo/.v25-preflight-records.json" "$repo/.v25-preflight-scratch" 1 "$python_bin"
  PYTHONPATH="$repo:$repo/scripts" "$python_bin" - "$fallback_script" \
    "$prompt_only_receipt" "${fallback_args[@]}" <<'PY'
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

script_path = Path(sys.argv[1]).resolve()
receipt_path = Path(sys.argv[2]).resolve()
receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
assert receipt["contract"] == "v25-vast-prompt-only-query-inputs-v1"
assert receipt["unconditional_bundle_contract"] is True
assert receipt["query_inputs_in_initial_solver_prompt"] is True
assert receipt["query_inputs_in_seeded_workspace"] is False
assert receipt["query_outputs_in_generation"] is False
assert receipt["host_query_execution_uses_explicit_inputs"] is True
changed = receipt["changed_files"]
evaluator_path = script_path.parent / "eval_opencode_precommit_reconcile_arc2.py"
assert changed["scripts/eval_opencode_precommit_reconcile_arc2.py"]["after_sha256"] == hashlib.sha256(
    evaluator_path.read_bytes()
).hexdigest()
harness_path = script_path.parent.parent / "src/modules/opencode_arc_runner.py"
assert changed["src/modules/opencode_arc_runner.py"]["after_sha256"] == hashlib.sha256(
    harness_path.read_bytes()
).hexdigest()
sys.argv = [str(script_path), *sys.argv[3:]]
spec = importlib.util.spec_from_file_location("v25_fallback_cli", script_path)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load fallback parser: {script_path}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
args = module.parse_args()
assert not hasattr(args, "prompt_only_test_inputs") or args.prompt_only_test_inputs is False
print("v25 fallback CLI parser accepted exact emitted arguments")
print("v25 prompt-only runtime receipt and source hashes verified")
panel = json.loads((script_path.parent.parent / "panel.json").read_text())
assert args.allowed_task_ids.split(",") == panel["task_ids"]
assert panel["source"]["sha256"] == hashlib.sha256(args.challenges.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory(prefix="opencode-v25-cpu-main-") as tmp:
    paths = {"--output": "submission.json", "--records-output": "records.json", "--scratch-root": "scratch"}
    for flag, name in paths.items():
        sys.argv[sys.argv.index(flag) + 1] = str(Path(tmp) / name)
    # A deadline shorter than the final buffer exercises the actual main's
    # selection/checkpoint path without dispatching an inference job.
    def reject_dispatch(*args, **kwargs):
        raise AssertionError("CPU preflight unexpectedly attempted model dispatch")
    module._evaluate_job = reject_dispatch
    assert module.main() == 0
    checkpoint = json.loads((Path(tmp) / "records.json").read_text())
    assert checkpoint["metadata"]["planned_task_count"] == 4, checkpoint["metadata"]
    assert checkpoint["metadata"]["planned_query_count"] == 8, checkpoint["metadata"]
    assert checkpoint["records"] == []
print("v25 actual fallback main selected 4 tasks / 8 queries and published its checkpoint")
if Path("/workspace").is_dir() and args.sandbox_network_mode == "proot":
    # Root-owned /root is not traversable after the sandbox drops to nobody.
    # Exercise the actual harness bind/UID path before loading model replicas.
    with tempfile.TemporaryDirectory(prefix="opencode-v25-exec-") as tmp:
        command = module.protocol.harness.build_proot_sandbox_command(
            scratch_dir=Path(tmp), command=["/opt/opencode", "--version"],
            proot_bin=str(script_path.parent.parent / "runtime/proot"),
            extra_binds=((Path(args.opencode_bin), "/opt/opencode"),),
            expose_host_proc_to_trusted_command=True,
            trusted_python_bin="/usr/bin/python3",
        )
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1.18.21" in result.stdout, result.stdout + result.stderr
        print("v25 actual PRoot sandbox executed frozen OpenCode " + result.stdout.strip())
PY
}

stop_pid() {
  local pid=${1:-}
  [[ -n "$pid" && -r "/proc/$pid/stat" ]] || return 0
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    [[ -r "/proc/$pid/stat" ]] || return 0
    sleep 1
  done
  kill -KILL "$pid" 2>/dev/null || true
}

stop_servers() {
  local pid alive deadline
  # Send TERM to every replica first, then wait once for the whole set.  The
  # old serial 30-second waits could exceed the experiment wall-clock cap.
  for pid in "${server_pids[@]}"; do
    [[ -r "/proc/$pid/stat" ]] && kill -TERM "$pid" 2>/dev/null || true
  done
  deadline=$((SECONDS + 30))
  while (( SECONDS < deadline )); do
    alive=0
    for pid in "${server_pids[@]}"; do
      [[ -r "/proc/$pid/stat" ]] && alive=$((alive + 1))
    done
    (( alive == 0 )) && break
    sleep 1
  done
  for pid in "${server_pids[@]}"; do
    [[ -r "/proc/$pid/stat" ]] && kill -KILL "$pid" 2>/dev/null || true
  done
  server_pids=()
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  stop_pid "$telemetry_pid"
  stop_servers
  if [[ "$completed" != true ]]; then
    printf '%s\n' "$rc" >"$root/TERMINAL.rc" 2>/dev/null || true
    printf 'failed_at=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
    (cd "$root" && find . -maxdepth 1 -type f ! -name PARTIAL_SHA256SUMS -print0 \
      | sort -z | xargs -0 sha256sum >PARTIAL_SHA256SUMS) 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM

cd "$repo"
verify_bundle_assets
verify_fallback_cli_contract /usr/bin/python3
if [[ "${V25_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  say "v25 bundle/runtime hash preflight passed"
  completed=true
  exit 0
fi

[[ ! -e "$root" ]] || { echo "refusing existing output root: $root" >&2; exit 2; }
mkdir -p "$root" /workspace/models "$HOME/.opencode/bin"
cp "$opencode_asset" "$HOME/.opencode/bin/opencode"
chmod 0755 "$HOME/.opencode/bin/opencode"
cp "$bwrap_asset" "$root/bwrap"
chmod 0755 "$root/bwrap"
cp "$proot_asset" "$root/proot"
chmod 0755 "$root/proot"
"$root/proot" --version >"$root/proot.version" 2>&1

gpu_csv="$root/gpu.csv"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader >"$gpu_csv"
[[ "$(wc -l <"$gpu_csv")" == 4 ]]
grep -q 'L4' "$gpu_csv"

if ! command -v cmake >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >"$root/apt-update.log" 2>&1
  apt-get install -y -qq --no-install-recommends build-essential cmake curl >"$root/apt-install.log" 2>&1
fi

host_python=/opt/conda/bin/python3
host_python_prefix=/opt/conda
if [[ ! -x "$host_python" ]]; then
  host_python=/usr/bin/python3
  host_python_prefix=
else
  dangling_conda_link=$(find /opt/conda -type l ! -exec test -e {} \; -print -quit 2>/dev/null || true)
  if [[ -n "$dangling_conda_link" ]]; then
    say "Conda prefix has dangling symlink ($dangling_conda_link); using system Python"
    host_python=/usr/bin/python3
    host_python_prefix=
  fi
fi
[[ -x "$host_python" ]]
[[ -z "$host_python_prefix" || -d "$host_python_prefix" ]]
python_prefix_args=()
if [[ -n "$host_python_prefix" ]]; then
  python_prefix_args+=(--sandbox-python-prefix "$host_python_prefix")
fi
if ! "$host_python" -c 'import numpy, scipy' >/dev/null 2>&1; then
  if [[ "$host_python" == "/usr/bin/python3" ]]; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >>"$root/apt-update.log" 2>&1
    apt-get install -y -qq --no-install-recommends python3-numpy python3-scipy \
      >"$root/apt-python-install.log" 2>&1
  else
    "$host_python" -m pip install --no-cache-dir 'numpy>=1.26,<3' 'scipy>=1.14,<1.16' >"$root/pip-install.log" 2>&1
  fi
fi
ln -sfn "$host_python" "$repo/.venv-python"
printf 'sandbox_python_bin=%s\nsandbox_python_prefix=%s\n' "$host_python" "${host_python_prefix:-none}" \
  >"$root/python.identity"

# Gate bash access on the exact frozen patched PRoot and its affirmative v23
# foreign-proc/runtime self-tests.  The native-write probe is checked too,
# because OpenCode 1.18.21 exposes native write through the edit permission.
"$host_python" - "$proot_hardening_receipt" "$proot_native_probe" "$proot_sha" <<'PY'
import json
import sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
native = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
expected = sys.argv[3]
assert receipt["proot"]["sha256"] == expected
assert receipt["proot"]["self_test"]["foreign_proc_fd_blocked"] is True
probe = receipt["sandbox_probe_evidence"]
assert probe["foreign_proc_fd_blocked"] is True
assert probe["hidden_paths_blocked"] is True
assert probe["python_runtime_write_denied"] is True
validation = native["probe"]["validation"]
assert validation["native_write_did_not_require_native_read"] is True
assert validation["native_write_replaced_existing_file"] is True
assert native["artifacts"]["proot"]["sha256"] == expected
print("PRoot hardening/native-write gate passed")
PY
printf 'proot_path=%s\nproot_sha256=%s\nproot_hardening_receipt=%s\n' \
  "$root/proot" "$(sha256sum "$root/proot" | awk '{print $1}')" "$proot_hardening_receipt" \
  >"$root/proot.identity"

if [[ ! -x "$llama_server" ]]; then
  [[ ! -e "$source_root" ]]
  tar -xzf "$source_archive" -C /workspace
  mv /workspace/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554 "$source_root"
  cmake -S "$source_root" -B "$build_root" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    >"$root/cmake-configure.log" 2>&1
  cmake --build "$build_root" --parallel "$(nproc)" --target llama-server \
    >"$root/cmake-build.log" 2>&1
  llama_server="$build_root/bin/llama-server"
  llama_library_path="$build_root/bin"
else
  if [[ "$llama_server" == "$runtime_assets/bin/llama-server" ]]; then
    runtime_assets_dir="$runtime_assets/bin"
  else
    runtime_assets_dir="$runtime_assets"
  fi
  for i in "${!prebuilt_llama_assets[@]}"; do
    asset="${prebuilt_llama_assets[$i]}"
    path="$runtime_assets_dir/$asset"
    [[ -f "$path" ]] || { echo "missing prebuilt llama asset: $path" >&2; exit 14; }
    actual=$(sha256sum "$path" | awk '{print $1}')
    [[ "$actual" == "${prebuilt_llama_asset_shas[$i]}" ]] || {
      echo "prebuilt llama asset SHA mismatch: $path expected=${prebuilt_llama_asset_shas[$i]} actual=$actual" >&2
      exit 15
    }
  done
  printf 'reused_prebuilt_llama_server=true\nsource=%s\nversion=%s\n' \
    "$llama_server" "$prebuilt_llama_version" >"$root/cmake-build.log"
  for i in "${!prebuilt_llama_assets[@]}"; do
    asset="${prebuilt_llama_assets[$i]}"
    printf '%s  %s\n' "${prebuilt_llama_asset_shas[$i]}" "$runtime_assets_dir/$asset" >>"$root/cmake-build.log"
  done
fi
[[ -x "$llama_server" ]]
sha256sum "$llama_server" >"$root/llama-server.sha256"

if [[ ! -f "$model" || "$(stat -c %s "$model" 2>/dev/null || true)" != "$model_bytes" || \
      "$(sha256sum "$model" 2>/dev/null | awk '{print $1}')" != "$model_sha" ]]; then
  curl --fail --location --retry 8 --retry-delay 5 --continue-at - --output "$model.part" "$model_url" \
    >"$root/model-download.log" 2>&1
  [[ "$(stat -c %s "$model.part")" == "$model_bytes" ]]
  printf '%s  %s\n' "$model_sha" "$model.part" | sha256sum -c -
  mv "$model.part" "$model"
fi
printf '%s  %s\n' "$model_sha" "$model" | sha256sum -c -

run_start=$(date +%s)
hard_deadline=$((run_start + total_wall_seconds))
for gpu in 0 1 2 3; do
  port=$((8001 + gpu))
  log_path="$root/llama-server-gpu${gpu}.log"
  CUDA_VISIBLE_DEVICES="$gpu" LD_LIBRARY_PATH="$llama_library_path:$build_root/bin" "$llama_server" \
    --model "$model" --host 127.0.0.1 --port "$port" --alias "$model_id" \
    --ctx-size 65536 --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 \
    --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 1 \
    --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 \
    --top-k 20 --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja \
    --reasoning on --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 \
    --no-reasoning-preserve --metrics >"$log_path" 2>&1 &
  server_pids+=("$!")
done
printf '%s\n' "${server_pids[@]}" >"$root/server.pids"

ready=0
startup_deadline=$((run_start + startup_timeout_seconds))
while (( ready < 4 && $(date +%s) < startup_deadline )); do
  ready=0
  for gpu in 0 1 2 3; do
    port=$((8001 + gpu))
    if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1 \
      && curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" | grep -q "$model_id"; then
      ready=$((ready + 1))
    fi
  done
  printf 'ready=%s/4\n' "$ready" >"$root/server-readiness.txt"
  (( ready == 4 )) && break
  sleep 5
done
(( ready == 4 )) || { echo "four-server readiness timeout" >&2; exit 20; }
ready_at=$(date +%s)
printf 'run_start=%s\nready_at=%s\nstartup_seconds=%s\n' "$run_start" "$ready_at" "$((ready_at - run_start))" >"$root/timing-startup.txt"
for gpu in 0 1 2 3; do
  port=$((8001 + gpu))
  curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$root/server-gpu${gpu}.props.json"
done
(while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits; sleep 5; done) \
  >"$root/gpu-telemetry.csv" &
telemetry_pid=$!

now=$(date +%s)
remaining=$((hard_deadline - now - cleanup_budget_seconds))
(( remaining > 180 )) || { echo "insufficient solver budget after startup" >&2; exit 21; }
say "running four-replica v25 smoke for ${remaining}s of the ${total_wall_seconds}s cap"
build_fallback_args "$root/submission.json" "$root/records.json" "$root/scratch" "$remaining" "$host_python"
fallback_args+=("${python_prefix_args[@]}")
set +e
timeout --signal=TERM --kill-after=20 "$remaining" env PYTHONPATH="$repo" \
  "$host_python" -u "$fallback_script" "${fallback_args[@]}" \
  2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$runner_rc" >"$root/runner.rc"
curl -fsS --max-time 10 "http://127.0.0.1:8001/metrics" >"$root/server.metrics.terminal.txt" || true
stop_pid "$telemetry_pid"
telemetry_pid=
cleanup_started_at=$(date +%s)
stop_servers
cleanup_finished_at=$(date +%s)
finished_at=$cleanup_finished_at
printf 'finished_at=%s\nhard_deadline=%s\nelapsed_after_artifacts=%s\ncleanup_started_at=%s\ncleanup_finished_at=%s\ncleanup_seconds=%s\nwall_cap_met=%s\nrunner_rc=%s\n' \
  "$finished_at" "$hard_deadline" "$((finished_at - run_start))" \
  "$cleanup_started_at" "$cleanup_finished_at" "$((cleanup_finished_at - cleanup_started_at))" \
  "$([[ "$finished_at" -le "$hard_deadline" ]] && echo true || echo false)" "$runner_rc" >"$root/timing-finish.txt"
if [[ -s "$root/records.json" && -s "$root/submission.json" ]]; then
  cp "$root/records.json" "$root/final.records.json"
fi
printf '%s\n' "$runner_rc" >"$root/TERMINAL.rc"
(cd "$root" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "v25 smoke complete runner_rc=$runner_rc"
exit "$runner_rc"
