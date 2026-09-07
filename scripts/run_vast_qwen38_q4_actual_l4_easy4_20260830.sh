#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=${VAST_GATE_BUNDLE:?VAST_GATE_BUNDLE is required}
readonly repo=${VAST_GATE_REPO:?VAST_GATE_REPO is required}
readonly root=${VAST_GATE_ROOT:?VAST_GATE_ROOT is required}
readonly plan=$bundle/docs/experiments/qwen38_q4_actual_l4_single_easy4_plan_20260830.json
readonly panel=$bundle/docs/experiments/qwen38_q4_replica_easy4_gh200a_panel_20260830.json
readonly source_root=/workspace/llama.cpp-fe8156f78
readonly source_archive=$bundle/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz
readonly source_archive_sha=e26beb2d3e45ea6fc3d611fa98b69159e1c3ca15473197375bd2af8b1cd281c1
readonly source_archive_bytes=36871166
readonly build_root=$source_root/build-cuda-sm89-allquants
readonly server=$build_root/bin/llama-server
readonly model_root=/workspace/models
readonly model=$model_root/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly model_url=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/f4480441d4fb4fe2e283c5d1e05d230195afd939/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly alias=qwen38-q4-q8kv-65k-actual-l4
readonly port=8001
readonly challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
readonly nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
server_pid=
telemetry_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

stop_pid() {
  local pid=${1:-}
  [[ -n "$pid" && -r "/proc/$pid/stat" ]] || return 0
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 90); do
    [[ -r "/proc/$pid/stat" ]] || return 0
    sleep 1
  done
  kill -KILL "$pid" 2>/dev/null || true
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  stop_pid "$telemetry_pid"
  stop_pid "$server_pid"
  if [[ "$completed" != true ]]; then
    printf '%s\n' "$rc" >"$root/TERMINAL.rc" 2>/dev/null || true
    printf 'failed_at=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
    (cd "$root" && find . -type f ! -name PARTIAL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >PARTIAL_SHA256SUMS) 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM

download_exact() {
  local url=$1 path=$2 expected_size=$3 expected_sha=$4 log=$5
  if [[ ! -f "$path" ]] || [[ "$(stat -c %s "$path" 2>/dev/null || true)" != "$expected_size" ]] \
      || [[ "$(sha256sum "$path" 2>/dev/null | awk '{print $1}')" != "$expected_sha" ]]; then
    curl --fail --location --retry 8 --retry-delay 5 --continue-at - \
      --output "$path.part" "$url" >"$log" 2>&1
    [[ "$(stat -c %s "$path.part")" == "$expected_size" ]]
    printf '%s  %s\n' "$expected_sha" "$path.part" | sha256sum -c -
    mv "$path.part" "$path"
  fi
  printf '%s  %s\n' "$expected_sha" "$path" | sha256sum -c -
}

wait_server() {
  for _ in $(seq 1 240); do
    kill -0 "$server_pid" 2>/dev/null || return 1
    if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      local model_id
      model_id=$(curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model_id" == "$alias" ]] && return 0
    fi
    sleep 5
  done
  return 1
}

[[ ! -e "$root" ]]
mkdir -p "$root" "$model_root" /home/jcole75 /home/jcole75/.opencode/bin "$repo/.venv/bin"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$plan" && -s "$panel" && -s "$challenges" && -s "$nvarc" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
cp "$plan" "$panel" "$root/"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader >"$root/gpu.csv"
grep -q 'L4' "$root/gpu.csv"
[[ "$(wc -l <"$root/gpu.csv")" == 1 ]]

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >"$root/apt-update.log" 2>&1
apt-get install -y -qq --no-install-recommends bubblewrap build-essential cmake curl git >"$root/apt-install.log" 2>&1
sandbox_args=(--opencode-sandbox --sandbox-network-mode landlock)
execution_mode=landlock_label_safe
if /usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true \
    >"$root/bwrap-preflight.log" 2>&1; then
  sandbox_args=(--opencode-sandbox --sandbox-network-mode isolated)
  execution_mode=bubblewrap_isolated
fi
printf '%s\n' "$execution_mode" >"$root/EXECUTION_MODE.txt"

host_python=/opt/conda/bin/python3
[[ -x "$host_python" ]] || host_python=/usr/bin/python3
ln -sfn "$host_python" "$repo/.venv/bin/python"
[[ -e /home/jcole75/arc2026 ]] || ln -s "$repo" /home/jcole75/arc2026
cp "$bundle/opencode" /home/jcole75/.opencode/bin/opencode
chmod 0755 /home/jcole75/.opencode/bin/opencode
python3 - "$bundle" "$repo" "$root/label_safety.json" <<'PY'
import json
import sys
from pathlib import Path

roots = [Path(sys.argv[1]), Path(sys.argv[2])]
matches = sorted(
    str(path)
    for root in roots
    for path in root.rglob("*")
    if path.is_file()
    and (
        "solution" in path.name.lower()
        or path.name in {"answers.json", "labels.json"}
    )
)
payload = {
    "generation_roots": [str(root) for root in roots],
    "solution_file_count": len(matches),
    "solution_files": matches,
}
Path(sys.argv[3]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
if matches:
    raise SystemExit(f"generation host contains forbidden solution-like files: {matches}")
PY
if ! "$host_python" -c 'import numpy, scipy' >/dev/null 2>&1; then
  "$host_python" -m pip install --no-cache-dir 'numpy>=1.26,<3' 'scipy>=1.14,<1.16' >"$root/pip-install.log" 2>&1
fi
PYTHONPATH="$repo:$repo/scripts" "$host_python" -c 'import run_nvarc_opencode_fallback' >"$root/evaluator-import.log" 2>&1
if [[ "$execution_mode" == landlock_label_safe ]]; then
  PYTHONPATH="$repo" "$host_python" - <<'PY' >"$root/landlock-preflight.log" 2>&1
from src.modules.opencode_arc_runner import landlock_abi_version

abi = landlock_abi_version()
print(f"landlock_abi={abi}")
if abi < 1:
    raise SystemExit("Landlock filesystem isolation is unavailable")
PY
fi

[[ "$(stat -c %s "$source_archive")" == "$source_archive_bytes" ]]
[[ "$(sha256sum "$source_archive" | awk '{print $1}')" == "$source_archive_sha" ]]
[[ ! -e "$source_root" ]]
tar -xzf "$source_archive" -C /workspace
mv /workspace/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554 "$source_root"
[[ -s "$source_root/CMakeLists.txt" && -d "$source_root/ggml" ]]
printf '%s  %s\n' "$source_archive_sha" "$source_archive" >"$root/llama-source.sha256"
cmake -S "$source_root" -B "$build_root" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  >"$root/cmake-configure.log" 2>&1
cmake --build "$build_root" --parallel "$(nproc)" --target llama-server >"$root/cmake-build.log" 2>&1
sha256sum "$server" >"$root/llama-server.sha256"

download_exact "$model_url" "$model" 17923394624 \
  bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$root/model-download.log"

LD_LIBRARY_PATH="$build_root/bin" CUDA_VISIBLE_DEVICES=0 \
  "$server" --model "$model" --host 127.0.0.1 --port "$port" --alias "$alias" \
    --ctx-size 65536 --n-gpu-layers 999 --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
    --threads 4 --parallel 1 --cont-batching --spec-type draft-mtp \
    --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --reasoning on \
    --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 \
    --no-reasoning-preserve --metrics >"$root/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$root/server.pid"
wait_server
curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$root/server.props.json"
curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/server.metrics.start.txt"
python3 - "$root/server.props.json" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
slots=int(p.get("total_slots") or p.get("n_parallel") or 0)
ctx=int(p.get("n_ctx") or p.get("default_generation_settings",{}).get("n_ctx") or 0)
if (slots,ctx)!=(1,65536): raise SystemExit(f"bad topology: {(slots,ctx)}")
PY
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory \
  --format=csv,noheader,nounits >"$root/server-memory.csv"
python3 - "$root/server-memory.csv" "$root/server-pid-namespace.json" "$server_pid" <<'PY'
import csv
import json
from pathlib import Path
import sys

rows = []
with Path(sys.argv[1]).open(newline="") as handle:
    for raw in csv.reader(handle):
        if len(raw) != 3:
            raise SystemExit(f"unexpected nvidia-smi compute row: {raw!r}")
        driver_pid = int(raw[0].strip())
        process_name = raw[1].strip()
        used_mib = int(raw[2].strip())
        rows.append({"driver_pid": driver_pid, "process_name": process_name, "used_mib": used_mib})

# Vast containers use a different PID namespace from the host-side NVIDIA
# driver, so the shell-visible server PID is not expected to equal driver_pid.
# Endpoint health and kill -0 above bind the server process; exclusivity here
# binds its GPU allocation without making an invalid cross-namespace equality.
if len(rows) != 1:
    raise SystemExit(f"expected exactly one GPU compute owner, found {rows!r}")
process_name = rows[0]["process_name"]
# On some Vast hosts, NVML can see the host-side driver PID and allocation but
# cannot resolve the process name across the container PID namespace.  The
# observed value is then exactly ``[Not Found]``.  Endpoint health, the served
# model id, ``kill -0`` on the shell-visible server PID, one-owner exclusivity,
# and the bounded memory allocation still identify the live server without an
# invalid cross-namespace name requirement.
if process_name != "[Not Found]" and "llama-server" not in process_name:
    raise SystemExit(f"unexpected GPU compute owner: {rows[0]!r}")
if not 1 <= rows[0]["used_mib"] <= 23000:
    raise SystemExit(f"unexpected llama-server memory: {rows[0]!r}")

payload = {
    "schema_version": "vast-llama-server-pid-namespace-binding-v1",
    "status": "PASS",
    "shell_visible_server_pid": int(sys.argv[3]),
    "pid_equality_required": False,
    "reason": "container and NVIDIA driver PID namespaces differ on Vast",
    "driver_process_name_available": process_name != "[Not Found]",
    "compute_owners": rows,
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

(while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits; sleep 5; done) >"$root/gpu-telemetry.csv" &
telemetry_pid=$!

say "running actual-L4 one-replica easy4 OpenCode gate"
set +e
timeout --signal=TERM --kill-after=60 8100 env PYTHONPATH="$repo" "$host_python" -u "$repo/scripts/run_nvarc_opencode_fallback.py" \
  --challenges "$challenges" --nvarc-submission "$nvarc" \
  --output "$root/submission.json" --records-output "$root/records.json" \
  --scratch-root "$root/scratch" --base-url "http://127.0.0.1:$port" \
  --model-id "$alias" --opencode-variant xhigh --progressive-repair-opencode-variant xhigh \
  --context-size 65536 --output-limit 32768 --stage-timeout 1800 \
  --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 --precommit-output-limit 1 \
  --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 --airv-mode single \
  --single-code-only --code-only-phase2-prompt --job-order visible-sjf \
  --concurrency 1 --deadline-seconds 7800 --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" --task-panel dev --prompt-only-test-inputs \
  --stop-on-training-pass --opencode-bin /home/jcole75/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap "${sandbox_args[@]}" \
  2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/server.metrics.terminal.txt" || true
if [[ -s "$root/records.json" && -s "$root/submission.json" ]]; then
  cp "$root/records.json" "$root/final.records.json"
fi
[[ "$runner_rc" -eq 0 && -s "$root/final.records.json" ]]
printf '%s\n' "$runner_rc" >"$root/TERMINAL.rc"
touch "$root/GENERATION_COMPLETE"
stop_pid "$telemetry_pid"
telemetry_pid=
stop_pid "$server_pid"
server_pid=
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "actual-L4 easy4 generation complete"
