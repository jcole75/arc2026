#!/usr/bin/env bash
set -Eeuo pipefail

# Positive-gate successor to native_r9_update2_dev8_pair.  Do not launch unless
# the preregistered gate in arc2_rlvr_update2_dev8_pair_successor_20260919.md
# passes on terminal, independently scored artifacts.

SETUP=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
WORK="$SETUP/native_r10_update2_dev8_replication"
NATIVE="$SETUP/native_r8_update2_ctxclamp"
SOURCE="$SETUP/native_source"
PYTHON="$SETUP/venv-lego/bin/python"
MODEL=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
TOKENIZER="$SETUP/reference-tokenizer"
ADAPTER="$SETUP/native_r6_reloadfix/speed_resume_002/update_002/policy_adapter"
DATA="$SETUP/dataset_official_v1"
PORT=18081

export PATH="$SETUP/venv-lego/bin:/usr/local/bin:/usr/bin:/bin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$SETUP/cache/hf" VLLM_CACHE_ROOT="$SETUP/cache/vllm"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export ARC_OPENCODE_SAMPLING_SEED=2026092001

mkdir "$WORK"
exec 9>"$SETUP/gpu.lock"
flock -n 9 || { echo 'GH200 GPU lock is occupied' >&2; exit 73; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo 'GH200 has an active compute process; refusing to interfere' >&2
  exit 74
fi

server_pid=''
base_pid=''
policy_pid=''
cleanup() {
  for pid in "$base_pid" "$policy_pid" "$server_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || true
    fi
  done
  for pid in "$base_pid" "$policy_pid" "$server_pid"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT INT TERM

"$PYTHON" - "$DATA" "$WORK" <<'PY'
import hashlib, json, pathlib, sys
data, out = map(pathlib.Path, sys.argv[1:])
manifest = json.loads((data/'MANIFEST.json').read_text())
challenges = json.loads((data/'actor/development_challenges.json').read_text())
ids = ['22eb0ac0','d37a1ef5','7c8af763','252143c9','ac605cbb','810b9b61','32e9702f','281123b4']
prior = {'136b0064','3ac3eb23','cb227835','b91ae062','fea12743','7b5033c1','0ca9ddb6','2697da3f'}
assert not (set(ids) & prior)
assert set(ids) <= set(manifest['splits']['development']['task_ids'])
assert not (set(ids) & set(manifest['splits']['train']['task_ids']))
panel = {tid: challenges[tid] for tid in ids}
raw = json.dumps(panel, sort_keys=True, separators=(',', ':')).encode()
digest = hashlib.sha256(raw).hexdigest()
assert digest == '79f4a1801dbcb4bda80636bcf9adbce368d433932a2187d333eccb3fcbed84f5'
(out/'challenges.json').write_text(json.dumps(panel) + '\n')
(out/'empty.json').write_text('{}\n')
(out/'PANEL.json').write_text(json.dumps({
    'schema': 'arc2-rlvr-task-disjoint-dev8-replication-v1',
    'selection': 'preregistered seed-20260920 random eight after excluding first dev8; query outcomes unread',
    'task_ids': ids, 'task_count': len(ids),
    'query_count': sum(len(panel[x]['test']) for x in ids),
    'challenges_sha256': digest,
    'source_manifest_sha256': hashlib.sha256((data/'MANIFEST.json').read_bytes()).hexdigest(),
    'actor_query_answers_present': False,
    'task_disjoint_from_rlvr_train': True,
    'task_disjoint_from_first_eval': True,
}, indent=2) + '\n')
PY

cat >"$WORK/PLAN.json" <<EOF
{
  "schema": "arc2-rlvr-update2-dev8-replication-plan-v1",
  "status": "starting",
  "base_model": "$MODEL",
  "adapter": "$ADAPTER",
  "served_models": ["base", "policy"],
  "shared_server": true,
  "concurrency_per_arm": 2,
  "total_concurrency": 4,
  "global_seconds_per_arm": 3600,
  "stage_seconds": 720,
  "rescue_seconds": 180,
  "selection_uses_query_outcomes": false,
  "scoring": "after both generation arms terminate, by separate host scorer",
  "promotion_claim": false
}
EOF

setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --tokenizer "$TOKENIZER" \
  --served-model-name base --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 4 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
  --enable-lora --max-lora-rank 32 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --generation-config vllm \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --lora-modules "policy=$ADAPTER" \
  >"$WORK/server.log" 2>&1 &
server_pid=$!

ready=0
for _ in $(seq 1 480); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo 'vLLM server exited during startup' >&2; exit 75
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$WORK/MODELS.json" 2>/dev/null; then
    ready=1; break
  fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'vLLM server readiness timeout' >&2; exit 76; }

run_arm() {
  local arm=$1 model_id=$2
  local out="$WORK/$arm"
  mkdir "$out"
  ARC_OPENCODE_SAMPLING_SEED=2026092001 "$PYTHON" -u "$NATIVE/native_entry.py" \
    --single-code-only --airv-mode single --prompt-only-test-inputs \
    --disable-runtime-recovery --disable-direct-candidates \
    --rlm-training-context --stop-on-training-pass --detailed-training-feedback \
    --context-size 32768 --output-limit 4096 --opencode-variant xhigh \
    --concurrency 2 --rlm-compaction-policy qwen27_nonthinking_matched \
    --deadline-seconds 3600 --final-buffer-seconds 60 --stage-timeout 720 \
    --no-write-rescue-timeout 180 --no-write-rescue-max-steps 0 \
    --no-write-rescue-disable-thinking --job-order challenge \
    --challenges "$WORK/challenges.json" --nvarc-submission "$WORK/empty.json" \
    --output "$out/submission.json" --records-output "$out/records.json" \
    --scratch-root "$out/scratch" --base-url "http://127.0.0.1:$PORT" \
    --model-id "$model_id" \
    --opencode-bin /lambda/nfs/east-3/arc2026-drm/opencode-1.18.23-linux-arm64 \
    --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
    --board-encoding digits >"$out/runner.log" 2>&1
}

started=$(date +%s)
run_arm base base & base_pid=$!
run_arm update2 policy & policy_pid=$!
set +e
wait "$base_pid"; base_rc=$?
wait "$policy_pid"; policy_rc=$?
set -e
base_pid=''; policy_pid=''

kill -TERM -- "-$server_pid" 2>/dev/null || true
wait "$server_pid" 2>/dev/null || true
server_pid=''

for arm in base update2; do
  if [[ -f "$WORK/$arm/records.json" ]]; then
    "$PYTHON" "$SOURCE/scripts/independent_rescore_opencode_records.py" \
      --records "$WORK/$arm/records.json" \
      --solutions "$DATA/grader/development_solutions.json" \
      --output "$WORK/$arm/SCORE.json"
  fi
done

finished=$(date +%s)
"$PYTHON" - "$WORK" "$started" "$finished" "$base_rc" "$policy_rc" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
def read(path):
    try: return json.loads(path.read_text())
    except Exception: return None
result={
 'schema':'arc2-rlvr-update2-dev8-replication-result-v1',
 'status':'complete' if sys.argv[4]=='0' and sys.argv[5]=='0' else 'arm_failure',
 'started_unix':int(sys.argv[2]),'finished_unix':int(sys.argv[3]),
 'elapsed_seconds':int(sys.argv[3])-int(sys.argv[2]),
 'base_returncode':int(sys.argv[4]),'update2_returncode':int(sys.argv[5]),
 'panel':read(root/'PANEL.json'),'base':read(root/'base/SCORE.json'),
 'update2':read(root/'update2/SCORE.json'),
 'query_labels_visible_to_generation':False,
}
if result['base'] and result['update2']:
 result['delta_update2_minus_base']={
  'official_top1_points':result['update2']['official_top1_points']-result['base']['official_top1_points'],
  'official_top2_points':result['update2']['official_top2_points']-result['base']['official_top2_points'],
  'query_top2':result['update2']['query_top2']-result['base']['query_top2'],
 }
(root/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY

exit $(( base_rc != 0 || policy_rc != 0 ))
