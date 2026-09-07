#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=${VAST_GATE_BUNDLE:?VAST_GATE_BUNDLE is required}
readonly repo=${VAST_GATE_REPO:?VAST_GATE_REPO is required}
readonly root=${VAST_GATE_ROOT:?VAST_GATE_ROOT is required}
readonly plan=$bundle/docs/experiments/qwen38_q4_sjf_codeonly_smoke2_vast_plan_20260903.json
readonly panel=$bundle/docs/experiments/qwen38_q4_sjf_codeonly_smoke2_vast_panel_20260903.json
readonly challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
readonly empty_submission=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
readonly source_archive=$bundle/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz
readonly source_root=/workspace/llama.cpp-fe8156f78
readonly build_root=$source_root/build-cuda-sm89-allquants
readonly server=$build_root/bin/llama-server
readonly model=/workspace/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly model_url=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/f4480441d4fb4fe2e283c5d1e05d230195afd939/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly model_sha=bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
readonly model_bytes=17923394624
readonly alias=qwen38-q4-sjf-codeonly-smoke2
readonly port=8001
server_pid=
telemetry_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

stop_pid() {
  local pid=${1:-}
  [[ -n "$pid" && -r "/proc/$pid/stat" ]] || return 0
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    [[ -r "/proc/$pid/stat" ]] || return 0
    sleep 1
  done
  kill -KILL "$pid" 2>/dev/null || true
}

# ShellCheck cannot see that this function is invoked by the trap below.
# shellcheck disable=SC2317
on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  stop_pid "$telemetry_pid"
  stop_pid "$server_pid"
  if [[ "$completed" != true ]]; then
    printf '%s\n' "$rc" >"$root/TERMINAL.rc" 2>/dev/null || true
    printf 'failed_at=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
    local partial_manifest
    partial_manifest=$(mktemp /tmp/qwen38-smoke2-partial-sha.XXXXXX)
    (cd "$root" && find . -type f ! -name PARTIAL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$partial_manifest") 2>/dev/null || true
    mv "$partial_manifest" "$root/PARTIAL_SHA256SUMS" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM

[[ ! -e "$root" ]]
mkdir -p "$root" /workspace/models /home/jcole75/.opencode/bin "$repo/.venv/bin"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
cp "$plan" "$panel" "$root/"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader >"$root/gpu.csv"
grep -q 'L4' "$root/gpu.csv"
[[ "$(wc -l <"$root/gpu.csv")" == 1 ]]

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >"$root/apt-update.log" 2>&1
apt-get install -y -qq --no-install-recommends bubblewrap build-essential cmake curl >"$root/apt-install.log" 2>&1
host_python=/opt/conda/bin/python3
[[ -x "$host_python" ]] || host_python=/usr/bin/python3
ln -sfn "$host_python" "$repo/.venv/bin/python"
[[ -e /home/jcole75/arc2026 ]] || ln -s "$repo" /home/jcole75/arc2026
cp "$bundle/opencode" /home/jcole75/.opencode/bin/opencode
chmod 0755 /home/jcole75/.opencode/bin/opencode
if ! "$host_python" -c 'import numpy, scipy' >/dev/null 2>&1; then
  "$host_python" -m pip install --no-cache-dir 'numpy>=1.26,<3' 'scipy>=1.14,<1.16' >"$root/pip-install.log" 2>&1
fi

python3 - "$bundle" "$repo" "$root/label_safety.json" <<'PY'
import json, sys
from pathlib import Path
roots = [Path(sys.argv[1]), Path(sys.argv[2])]
matches = sorted(str(path) for base in roots for path in base.rglob('*') if path.is_file() and ('solution' in path.name.lower() or path.name in {'answers.json', 'labels.json'}))
payload = {'generation_roots': [str(p) for p in roots], 'solution_file_count': len(matches), 'solution_files': matches}
Path(sys.argv[3]).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
if matches:
    raise SystemExit(f'forbidden solution-like files in generation bundle: {matches}')
PY

if [[ ! -x "$server" ]]; then
  [[ ! -e "$source_root" ]]
  tar -xzf "$source_archive" -C /workspace
  mv /workspace/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554 "$source_root"
  cmake -S "$source_root" -B "$build_root" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 >"$root/cmake-configure.log" 2>&1
  cmake --build "$build_root" --parallel "$(nproc)" --target llama-server >"$root/cmake-build.log" 2>&1
else
  printf 'reused_verified_build=true\n' >"$root/cmake-build.log"
fi
sha256sum "$server" >"$root/llama-server.sha256"

if [[ ! -f "$model" || "$(stat -c %s "$model" 2>/dev/null || true)" != "$model_bytes" || "$(sha256sum "$model" 2>/dev/null | awk '{print $1}')" != "$model_sha" ]]; then
  curl --fail --location --retry 8 --retry-delay 5 --continue-at - --output "$model.part" "$model_url" >"$root/model-download.log" 2>&1
  [[ "$(stat -c %s "$model.part")" == "$model_bytes" ]]
  printf '%s  %s\n' "$model_sha" "$model.part" | sha256sum -c -
  mv "$model.part" "$model"
fi
printf '%s  %s\n' "$model_sha" "$model" | sha256sum -c -

LD_LIBRARY_PATH="$build_root/bin" CUDA_VISIBLE_DEVICES=0 "$server" --model "$model" --host 127.0.0.1 --port "$port" --alias "$alias" --ctx-size 65536 --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 1 --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --reasoning on --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 --no-reasoning-preserve --metrics >"$root/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$root/server.pid"
for _ in $(seq 1 240); do
  kill -0 "$server_pid"
  if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS --max-time 10 "http://127.0.0.1:$port/v1/models" | tee "$root/server.models.json" | grep -q "$alias"
curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$root/server.props.json"
(while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits; sleep 5; done) >"$root/gpu-telemetry.csv" &
telemetry_pid=$!

sandbox_args=(--opencode-sandbox --sandbox-network-mode landlock)
execution_mode=landlock_label_safe
if /usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true >"$root/bwrap-preflight.log" 2>&1; then
  sandbox_args=(--opencode-sandbox --sandbox-network-mode isolated)
  execution_mode=bubblewrap_isolated
fi
printf '%s\n' "$execution_mode" >"$root/EXECUTION_MODE.txt"

say "running SJF full-context code-only smoke2"
set +e
timeout --signal=TERM --kill-after=60 2700 env PYTHONPATH="$repo" "$host_python" -u "$repo/scripts/run_nvarc_opencode_fallback.py" --challenges "$challenges" --nvarc-submission "$empty_submission" --output "$root/submission.json" --records-output "$root/records.json" --scratch-root "$root/scratch" --base-url "http://127.0.0.1:$port" --model-id "$alias" --opencode-variant xhigh --context-size 65536 --output-limit 32768 --stage-timeout 1200 --max-unmodified-solver-steps 6 --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 --precommit-output-limit 1 --direct-output-limit 8192 --direct-candidate-output-limit 12288 --final-candidate-reasoning-budget 2048 --no-write-rescue-timeout 600 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 --concurrency 1 --airv-mode single --job-order visible-sjf --single-code-only --code-only-phase2-prompt --detailed-training-feedback --prompt-only-test-inputs --deadline-seconds 2580 --final-buffer-seconds 60 --task-panel-manifest "$panel" --task-panel dev --opencode-bin /home/jcole75/.opencode/bin/opencode --bwrap-bin /usr/bin/bwrap "${sandbox_args[@]}" 2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/server.metrics.terminal.txt" || true
[[ -s "$root/records.json" && -s "$root/submission.json" ]]
cp "$root/records.json" "$root/final.records.json"
printf '%s\n' "$runner_rc" >"$root/runner.rc"
stop_pid "$telemetry_pid"
telemetry_pid=
stop_pid "$server_pid"
server_pid=
printf '%s\n' "$runner_rc" >"$root/TERMINAL.rc"
if (( runner_rc != 0 )); then
  printf 'failed_at=%s\nrunner_rc=%s\n' "$(date -u +%FT%TZ)" "$runner_rc" >"$root/FAILED"
fi
manifest_tmp=$(mktemp /tmp/qwen38-smoke2-sha.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "remote generation terminal runner_rc=$runner_rc"
exit "$runner_rc"
