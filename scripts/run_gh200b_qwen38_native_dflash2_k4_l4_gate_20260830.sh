#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=/home/ubuntu/arc2026-staged/qwen38-native-dflash2-k4-l4-gate-20260830
readonly control_root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_l4_gate_gh200b_20260830
readonly predecessor=/home/ubuntu/arc2026/eval_out/qwen38_native_mtp1_l4_gate_gh200b_20260830
readonly root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_k4_l4_gate_gh200b_20260830
readonly runtime_root=/home/ubuntu/llama.cpp-dflash2-0b5be7e4/build-cuda-sm90
readonly server=$runtime_root/bin/llama-server
readonly base=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
readonly draft=/home/ubuntu/models/qwen38-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
readonly container=qwen38-nvfp4-opencode-taskgroup-c30
readonly alias=qwen38-native-spec-gate
server_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
stop_server() {
  if [[ -n "${server_pid:-}" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 90); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  server_pid=
}
restore_vllm() {
  stop_server
  sudo docker start "$container" >/dev/null 2>&1 || true
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]] && return 0
    fi
    sleep 10
  done
  return 1
}
on_exit() {
  local rc=$?
  set +e
  restore_vllm
  if [[ "$completed" != true && -d "$root" ]]; then printf 'exit_code=%s timestamp=%s\n' "$rc" "$(date -Is)" >"$root/FAILED"; fi
  exit "$rc"
}
trap on_exit EXIT

[[ ! -e "$root" ]]
mkdir -p "$root"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$control_root" && sha256sum -c --quiet SHA256SUMS)
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$control_root/RESULT_COMPLETE" && -s "$control_root/mtp2.json" && -f "$predecessor/RESULT_COMPLETE" ]]
printf '%s  %s\n' bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372 "$base" | sha256sum -c -
printf '%s  %s\n' d3a1cffb6ad764ed3a3e513de43eff7af064de7ae4a393b2fa2d657a48fdce76 "$server" | sha256sum -c -
printf '%s  %s\n' 1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd "$draft" | sha256sum -c -
[[ "$(git -C /home/ubuntu/llama.cpp-dflash2-0b5be7e4 rev-parse HEAD)" == 0b5be7e4a25862bc2777d0c47eae18788a8c963a ]]
! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
[[ "$(sudo docker inspect "$container" --format '{{.State.Running}}')" == true ]]
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
sudo docker stop -t 90 "$container" >/dev/null
for _ in $(seq 1 90); do pgrep -af '[V]LLM::EngineCore' | grep -q . || break; sleep 1; done
! pgrep -af '[V]LLM::EngineCore' | grep -q .

LD_LIBRARY_PATH="$runtime_root/bin" CUDA_VISIBLE_DEVICES=0 \
  "$server" --model "$base" --host 127.0.0.1 --port 8001 --alias "$alias" \
    --ctx-size 65536 --n-gpu-layers 999 --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
    --threads 4 --parallel 1 --cont-batching --temp 1.0 --top-p 0.95 --top-k 20 \
    --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja \
    --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
    --reasoning-budget 8192 --no-reasoning-preserve --metrics \
    --spec-type draft-dflash --spec-draft-model "$draft" --spec-draft-n-max 4 \
    --spec-draft-ngl 999 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
    >"$root/dflash2_k4.server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$root/dflash2_k4.server.pid"
for _ in $(seq 1 180); do
  kill -0 "$server_pid" 2>/dev/null
  if curl -fsS --max-time 5 http://127.0.0.1:8001/health >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS --max-time 5 http://127.0.0.1:8001/health >/dev/null
curl -fsS --max-time 10 http://127.0.0.1:8001/props >"$root/dflash2_k4.props.json"
memory=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | awk -F, -v p="$server_pid" '{gsub(/ /,"",$1);gsub(/ /,"",$2);if($1==p){print $2;found=1}} END{if(!found)exit 1}')
printf '%s\n' "$memory" >"$root/dflash2_k4.loaded_memory_mib.txt"
if [[ ! "$memory" =~ ^[0-9]+$ || "$memory" -gt 23000 ]]; then
  stop_server
  python3 - "$root/result.json" "$memory" <<'PY'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'promoted':False,'reason':'memory_exceeds_l4_gate','loaded_memory_mib':int(sys.argv[2]),'maximum_process_memory_mib':23000},indent=2,sort_keys=True)+'\n')
PY
  touch "$root/REJECTED"
else
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label dflash2_k4 --endpoint http://127.0.0.1:8001 --model "$alias" \
    --concurrency 1 --rounds 1 --repetitions 1 --max-tokens 128 --thinking-budget 64 \
    --temperature 0 --seed 260830 --timeout 600 --output "$root/dflash2_k4.warmup.json" >"$root/dflash2_k4.warmup.stdout.log"
  python3 "$bundle/scripts/benchmark_vllm_multiturn_spec_decode.py" \
    --label dflash2_k4 --endpoint http://127.0.0.1:8001 --model "$alias" \
    --concurrency 1 --rounds 3 --repetitions 2 --max-tokens 1024 --thinking-budget 512 \
    --temperature 0 --seed 260830 --timeout 900 --output "$root/dflash2_k4.json" >"$root/dflash2_k4.stdout.log"
  curl -fsS --max-time 10 http://127.0.0.1:8001/metrics >"$root/dflash2_k4.terminal.metrics.txt"
  stop_server
  cp "$control_root/mtp2.json" "$root/mtp2.control.json"
  set +e
  python3 "$bundle/scripts/compare_matched_spec_decode_benchmarks.py" \
    --control "$root/mtp2.control.json" --challenger "$root/dflash2_k4.json" \
    --minimum-speedup 1.10 --output "$root/result.json" >"$root/comparison.stdout.log"
  compare_rc=$?
  set -e
  python3 - "$root/result.json" "$memory" "$compare_rc" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads(p.read_text())
d.update({'maximum_process_memory_mib':23000,'dflash2_k4_loaded_memory_mib':int(sys.argv[2]),'comparison_exit_code':int(sys.argv[3])})
p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
(p.parent/('PROMOTED' if d['promoted'] else 'REJECTED')).write_text('terminal\n')
PY
fi
cp "$bundle/docs/experiments/qwen38_native_dflash2_k4_l4_gate_gh200b_plan_20260830.json" "$root/"
touch "$root/RESULT_COMPLETE"
manifest=$(mktemp /tmp/qwen38-native-dflash2-k4-result-manifest.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "native DFlash2 K4 L4 gate complete: $(cat "$root/result.json")"
