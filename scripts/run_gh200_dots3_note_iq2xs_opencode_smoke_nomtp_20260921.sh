#!/usr/bin/env bash
set -Eeuo pipefail

# Guarded dots3-note IQ2_XS admission, speed, and OpenCode ARC smoke on GH200.
# The service may be queued while another owner holds gpu.lock, but it never
# stops or alters the predecessor workload.

readonly setup='/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1'
readonly run='/home/ubuntu/arc2026-staged/dots3-note-iq2xs-opencode-smoke-nomtp-20260921'
readonly fetch='/home/ubuntu/arc2026-staged/dots3-note-iq2xs-fetch-20260921'
readonly model_dir='/home/ubuntu/models/dots3-note-prev-iq2xs-b5e996be/dots-studio_dots3-note-prev-IQ2_XS'
readonly model="$model_dir/dots-studio_dots3-note-prev-IQ2_XS-00001-of-00003.gguf"
readonly llama_commit='58367713a6935c0810103378144008df32e3d5db'
readonly llama_src="/home/ubuntu/llama.cpp-dots3-${llama_commit:0:8}"
readonly llama_build="$llama_src/build-cuda-sm90"
readonly server="$llama_build/bin/llama-server"
readonly bundle='/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_holdout30_rescue_fixed_20260921/bundle'
readonly harness="$bundle/harness"
readonly rlvr="$bundle/rlvr"
readonly python="$setup/venv-lego/bin/python"
readonly opencode='/home/ubuntu/.opencode/bin/opencode'
readonly panel_source='/lambda/nfs/east-3/arc2026-drm/runs/swift_qwen38_27b_gh200_20260913_v1/bundle/challenges.json'
readonly solutions='/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json'
readonly scorer='/home/ubuntu/arc2026-staged/independent_rescore_opencode_records.py'
readonly port=18089
readonly proxy_port=18489
readonly alias='dots3-note-iq2-xs'

mkdir -p "$run"
python3 - "$run/PLAN.json" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
  'schema': 'dots3-note-iq2xs-opencode-smoke-nomtp-v2',
  'status': 'queued',
  'model': 'bartowski/dots-studio_dots3-note-prev-GGUF:IQ2_XS',
  'model_revision': 'b5e996be8568b43a95c1b2ab9ae1ec0eab6cf6a0',
  'quant_size_gb_decimal': 84.26,
  'llama_cpp_commit': '58367713a6935c0810103378144008df32e3d5db',
  'server': {'parallel': 2, 'total_context_tokens': 32768,
             'nominal_context_per_slot': 16384, 'mtp': False},
  'arc_smoke': {'source_panel': 'same four-task/eight-query panel used by the prior Swift GH200 pilot',
                'tasks_used': 2, 'concurrency': 2, 'external_wall_cap_seconds': 7200,
                'query_labels_visible_to_generation': False},
  'purpose': 'Retry admission without MTP after isolating a deterministic llama.cpp draft-mtp loader segfault.',
}, indent=2, sort_keys=True) + '\n')
PY
printf '{"status":"waiting_for_download","updated_unix":%s}\n' "$(date +%s)" >"$run/STATUS.json"

while [[ ! -f "$fetch/FETCH_COMPLETE.json" ]]; do
  if [[ -f "$fetch/STATUS.json" ]] && grep -q '"failed"' "$fetch/STATUS.json"; then
    echo 'model fetch failed' >&2
    exit 70
  fi
  sleep 30
done
(cd "$fetch" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$model" ]] || { echo "missing first model shard: $model" >&2; exit 71; }

printf '{"status":"waiting_for_gpu_lock","updated_unix":%s}\n' "$(date +%s)" >"$run/STATUS.json"
exec 9>"$setup/gpu.lock"
flock 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo 'gpu.lock became available while an unowned compute process was active' >&2
  exit 72
fi

printf '{"status":"building_runtime","updated_unix":%s}\n' "$(date +%s)" >"$run/STATUS.json"
if [[ ! -d "$llama_src/.git" ]]; then
  git init "$llama_src" >"$run/git-init.log" 2>&1
  git -C "$llama_src" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$llama_src" fetch --depth 1 origin "$llama_commit" >"$run/git-fetch.log" 2>&1
  git -C "$llama_src" checkout --detach FETCH_HEAD >"$run/git-checkout.log" 2>&1
fi
[[ "$(git -C "$llama_src" rev-parse HEAD)" == "$llama_commit" ]]
if [[ ! -x "$server" ]]; then
  cmake -S "$llama_src" -B "$llama_build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=90 >"$run/cmake-configure.log" 2>&1
  cmake --build "$llama_build" --parallel 8 --target llama-server \
    >"$run/cmake-build.log" 2>&1
fi
"$server" --version >"$run/llama-version.txt" 2>&1
sha256sum "$server" >"$run/llama-server.sha256"

python3 - "$panel_source" "$run/challenges.json" <<'PY'
import json, pathlib, sys
source, target = map(pathlib.Path, sys.argv[1:])
tasks = json.loads(source.read_text())
assert len(tasks) == 4 and sum(len(x['test']) for x in tasks.values()) == 8
chosen = {k: tasks[k] for k in list(tasks)[:2]}
assert all(set(q) == {'input'} for t in chosen.values() for q in t['test'])
target.write_text(json.dumps(chosen) + '\n')
PY
printf '{}\n' >"$run/empty.json"

server_pid=''
proxy_pid=''
runner_pid=''
cleanup() {
  local p
  for p in "$runner_pid" "$proxy_pid" "$server_pid"; do
    if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
      kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
    fi
  done
  for p in "$runner_pid" "$proxy_pid" "$server_pid"; do
    [[ -z "$p" ]] || wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM
mark_failed() {
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    printf '{"status":"failed","returncode":%s,"updated_unix":%s}\n' \
      "$rc" "$(date +%s)" >"$run/STATUS.json"
  fi
}
trap mark_failed ERR

started=$(date +%s)
printf '{"status":"server_starting","started_unix":%s}\n' "$started" >"$run/STATUS.json"
setsid env LD_LIBRARY_PATH="$llama_build/bin" CUDA_VISIBLE_DEVICES=0 \
  "$server" --model "$model" --host 127.0.0.1 --port "$port" --alias "$alias" \
  --ctx-size 32768 --parallel 2 --n-gpu-layers 999 --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
  --threads 8 --cont-batching --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --metrics \
  --spec-type none --no-webui >"$run/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run/server.pid"

ready=0
for _ in $(seq 1 360); do
  kill -0 "$server_pid" 2>/dev/null || break
  if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 5
done
[[ "$ready" == 1 ]] || { echo 'llama-server did not become ready' >&2; exit 73; }
ready_unix=$(date +%s)
curl -fsS --max-time 30 "http://127.0.0.1:$port/props" >"$run/server-props.json"
curl -fsS --max-time 30 "http://127.0.0.1:$port/slots" >"$run/server-slots.json"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$run/gpu-ready.csv"
python3 - "$run/SERVER_READY.json" "$started" "$ready_unix" <<'PY'
import json, pathlib, sys
s, r = int(sys.argv[2]), int(sys.argv[3])
pathlib.Path(sys.argv[1]).write_text(json.dumps({
  'started_unix': s, 'ready_unix': r, 'startup_seconds': r-s,
}, indent=2, sort_keys=True) + '\n')
PY

# First verify ordinary chat generation, usage accounting, and throughput.
"$python" - "$port" "$alias" "$run/chat-smoke.json" <<'PY'
import json, pathlib, sys, time, urllib.request
port, model, output = int(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
body = json.dumps({
  'model': model,
  'messages': [{'role':'user','content':'Return exactly the word READY, followed by one short sentence explaining what 17 + 28 equals.'}],
  'temperature': 0.0, 'max_tokens': 128,
  'chat_template_kwargs': {'enable_thinking': False},
}).encode()
request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=body,
                                 headers={'Content-Type':'application/json'})
started = time.monotonic()
with urllib.request.urlopen(request, timeout=600) as response:
    result = json.load(response)
result['_elapsed_seconds'] = time.monotonic() - started
output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
content = result['choices'][0]['message'].get('content') or ''
if not content.strip(): raise SystemExit('empty chat response')
PY

setsid "$python" "$bundle/capture_openai_http_traffic_eval_v3.py" \
  --listen-host 127.0.0.1 --listen-port "$proxy_port" \
  --upstream-host 127.0.0.1 --upstream-port "$port" \
  --capture-root "$run/capture" --include-usage \
  --client-model-id "$alias" --upstream-model-id "$alias" \
  >"$run/proxy.log" 2>&1 &
proxy_pid=$!
sleep 2

printf '{"status":"arc_smoke_running","updated_unix":%s}\n' "$(date +%s)" >"$run/STATUS.json"
set +e
setsid env ARC_OPENCODE_SAMPLING_SEED=2026092103 \
  ARC_RLVR_SOURCE="$harness" ARC_RLVR_SETUP="$setup" \
  timeout --signal=TERM --kill-after=60 7200 \
  "$python" -u "$rlvr/rlvr_harness_native_entry.py" \
    --single-code-only --airv-mode single --prompt-only-test-inputs --board-encoding digits \
    --disable-runtime-recovery --disable-direct-candidates --rlm-training-context \
    --deadline-seconds 0 --final-buffer-seconds 0 --no-task-timeout \
    --context-size 16384 --output-limit 8192 --opencode-variant xhigh \
    --stop-on-training-pass --detailed-training-feedback --concurrency 2 \
    --autonomous-artifact-contract --solver-tool-first --repeated-observation-guard \
    --max-unmodified-solver-steps 6 --no-write-rescue-timeout inf \
    --no-write-rescue-variant xhigh --no-write-rescue-max-steps 0 \
    --no-write-rescue-disable-thinking \
    --challenges "$run/challenges.json" --nvarc-submission "$run/empty.json" \
    --output "$run/submission.json" --records-output "$run/records.json" \
    --scratch-root "$run/scratch" --base-url "http://127.0.0.1:$proxy_port" \
    --model-id "$alias" --opencode-bin "$opencode" --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox --sandbox-network-mode isolated \
    >"$run/runner.log" 2>&1 &
runner_pid=$!
wait "$runner_pid"
runner_rc=$?
runner_pid=''
set -e

if [[ -f "$run/records.json" ]]; then
  "$python" "$scorer" --records "$run/records.json" \
    --solutions "$solutions" --output "$run/SCORE.json"
fi

finished=$(date +%s)
python3 - "$run" "$started" "$finished" "$runner_rc" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); started, finished, rc = map(int, sys.argv[2:])
def read(name):
    p=root/name
    try: return json.loads(p.read_text())
    except Exception: return None
score=read('SCORE.json'); chat=read('chat-smoke.json') or {}
usage=chat.get('usage') or {}; completion=int(usage.get('completion_tokens',0) or 0)
elapsed=float(chat.get('_elapsed_seconds',0) or 0)
result={
  'schema':'dots3-note-iq2xs-opencode-smoke-nomtp-result-v2',
  'status':'complete' if rc==0 and score else ('budget_censored' if rc==124 else 'failed'),
  'started_unix':started, 'finished_unix':finished, 'elapsed_seconds':finished-started,
  'runner_returncode':rc, 'score':score,
  'chat_completion_tokens':completion, 'chat_elapsed_seconds':elapsed,
  'chat_tokens_per_second':completion/elapsed if elapsed else None,
  'query_labels_visible_to_generation':False,
}
(root/'RESULT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
(root/'STATUS.json').write_text(json.dumps({'status':result['status'],'updated_unix':finished},indent=2)+'\n')
PY
