#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=${VAST_GATE_BUNDLE:-/workspace/qwen38-native-dflash2-actual-l4-gate-20260830}
readonly root=${VAST_GATE_ROOT:-/workspace/qwen38-native-dflash2-actual-l4-gate-result-20260830}
readonly plan=$bundle/docs/experiments/qwen38_native_dflash2_actual_l4_gate_plan_20260830.json
readonly source_root=/workspace/llama.cpp-dflash2-0b5be7e4
readonly build_root=$source_root/build-cuda-sm89
readonly server=$build_root/bin/llama-server
readonly model_root=/workspace/models
readonly base=$model_root/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft=$model_root/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly base_url=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/f4480441d4fb4fe2e283c5d1e05d230195afd939/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft_url=https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/resolve/51962825493a48b846b40126d35c799ac4093ad0/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly alias=qwen38-native-spec-actual-l4
readonly port=8001
server_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

stop_server() {
  if [[ -n "${server_pid:-}" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 90); do
      kill -0 "$server_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  server_pid=
}
on_exit() {
  local rc=$?
  set +e
  stop_server
  if [[ "$completed" != true && -d "$root" ]]; then
    printf '%s\n' "$rc" >"$root/TERMINAL.rc"
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED"
    (cd "$root" && find . -type f ! -name PARTIAL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >PARTIAL_SHA256SUMS)
  fi
  exit "$rc"
}
trap on_exit EXIT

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

process_memory_mib() {
  nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits |
    awk -F, -v p="$server_pid" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==p) {print $2; found=1}} END {if (!found) exit 1}'
}

wait_server() {
  for _ in $(seq 1 180); do
    kill -0 "$server_pid" 2>/dev/null || return 1
    if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      local model
      model=$(curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == "$alias" ]] && return 0
    fi
    sleep 5
  done
  return 1
}

launch_arm() {
  local arm=$1
  shift
  say "loading $arm"
  LD_LIBRARY_PATH="$build_root/bin" CUDA_VISIBLE_DEVICES=0 \
    "$server" --model "$base" --host 127.0.0.1 --port "$port" --alias "$alias" \
      --ctx-size 65536 --n-gpu-layers 999 --flash-attn on \
      --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
      --threads 4 --parallel 1 --cont-batching --temp 1.0 --top-p 0.95 --top-k 20 \
      --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja \
      --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
      --reasoning-budget 8192 --no-reasoning-preserve --metrics "$@" \
      >"$root/$arm.server.log" 2>&1 &
  server_pid=$!
  printf '%s\n' "$server_pid" >"$root/$arm.server.pid"
  wait_server
  curl -fsS --max-time 10 "http://127.0.0.1:$port/props" >"$root/$arm.props.json"
  process_memory_mib >"$root/$arm.loaded_memory_mib.txt"
  [[ "$(cat "$root/$arm.loaded_memory_mib.txt")" -le 23000 ]]
}

run_benchmark() {
  local arm=$1
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 1 --repetitions 1 --max-tokens 256 \
    --thinking-budget 128 --temperature 0 --seed 260829 --timeout 600 \
    --output "$root/$arm.warmup.json" >"$root/$arm.warmup.stdout.log"
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label "$arm" --endpoint "http://127.0.0.1:$port" --model "$alias" \
    --concurrency 1 --rounds 3 --repetitions 3 --max-tokens 4096 \
    --thinking-budget 512 --temperature 0 --seed 260830 --timeout 1500 \
    --output "$root/$arm.json" >"$root/$arm.stdout.log"
  curl -fsS --max-time 10 "http://127.0.0.1:$port/metrics" >"$root/$arm.terminal.metrics.txt"
  process_memory_mib >"$root/$arm.terminal_memory_mib.txt"
}

[[ ! -e "$root" ]]
mkdir -p "$root" "$model_root"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader >"$root/gpu.csv"
grep -q 'L4' "$root/gpu.csv"
[[ "$(wc -l <"$root/gpu.csv")" == 1 ]]

if ! command -v cmake >/dev/null || ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update >"$root/apt-update.log" 2>&1
  apt-get install -y --no-install-recommends cmake git curl build-essential >"$root/apt-install.log" 2>&1
fi
if [[ ! -d "$source_root/.git" ]]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$source_root" >"$root/git-clone.log" 2>&1
fi
git -C "$source_root" fetch --depth 1 origin 0b5be7e4a25862bc2777d0c47eae18788a8c963a >"$root/git-fetch.log" 2>&1
git -C "$source_root" checkout --detach 0b5be7e4a25862bc2777d0c47eae18788a8c963a >"$root/git-checkout.log" 2>&1
[[ "$(git -C "$source_root" rev-parse HEAD)" == 0b5be7e4a25862bc2777d0c47eae18788a8c963a ]]
cmake -S "$source_root" -B "$build_root" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 >"$root/cmake-configure.log" 2>&1
cmake --build "$build_root" --parallel "$(nproc)" --target llama-server >"$root/cmake-build.log" 2>&1
"$server" --help | grep -q draft-dflash
sha256sum "$server" >"$root/llama-server.sha256"

download_exact "$base_url" "$base" 17923394624 \
  bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$root/base-download.log"
download_exact "$draft_url" "$draft" 1143006816 \
  1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd "$root/draft-download.log"

declare -A spec_args
spec_args[mtp2]='--spec-type draft-mtp --spec-draft-n-max 2'
spec_args[dflash2_k4]='--spec-type draft-dflash --spec-draft-n-max 4'
spec_args[dflash2_k7]='--spec-type draft-dflash --spec-draft-n-max 7'
for arm in mtp2 dflash2_k4 dflash2_k7; do
  read -r -a args <<<"${spec_args[$arm]}"
  if [[ "$arm" == dflash2_* ]]; then
    args+=(--spec-draft-model "$draft" --spec-draft-ngl 999 \
      --spec-draft-type-k q8_0 --spec-draft-type-v q8_0)
  fi
  launch_arm "$arm" "${args[@]}"
  run_benchmark "$arm"
  stop_server
  sleep 5
done

for arm in dflash2_k4 dflash2_k7; do
  set +e
  python3 "$bundle/scripts/compare_vllm_spec_decode_benchmarks.py" \
    --mtp "$root/mtp2.json" --dflash "$root/$arm.json" --minimum-speedup 1.05 \
    --output "$root/$arm.comparison.json" >"$root/$arm.comparison.stdout.log"
  printf '%s\n' "$?" >"$root/$arm.comparison.exit_code.txt"
  set -e
done

python3 - "$root" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for arm in ("dflash2_k4", "dflash2_k7"):
    row = json.loads((root / f"{arm}.comparison.json").read_text())
    row["arm"] = arm
    row["loaded_memory_mib"] = int((root / f"{arm}.loaded_memory_mib.txt").read_text())
    rows.append(row)
passing = [r for r in rows if r.get("promoted")]
selected = max(passing, key=lambda r: (min(r["wall_speedup"], r["throughput_speedup"]), r["arm"])) if passing else None
payload = {
    "status": "complete",
    "hardware": "actual NVIDIA L4",
    "promoted": selected is not None,
    "selected_candidate": selected["arm"] if selected else "mtp2",
    "reason": "best DFlash2 arm clearing matched 1.05x gates" if selected else "no DFlash2 arm cleared matched 1.05x gates",
    "control_loaded_memory_mib": int((root / "mtp2.loaded_memory_mib.txt").read_text()),
    "challengers": rows,
}
(root / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
(root / ("PROMOTED" if selected else "REJECTED")).write_text(payload["selected_candidate"] + "\n")
PY

cp "$plan" "$root/"
touch "$root/RESULT_COMPLETE"
printf '0\n' >"$root/TERMINAL.rc"
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "actual-L4 DFlash2 gate complete: $(cat "$root/result.json")"
