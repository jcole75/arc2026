#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=${HOLDOUT_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-canonical-sft-holdout15-confirm-20260902}
sweep=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft29_checkpoint_sweep_gh200b_20260902
root=${HOLDOUT_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_holdout15_confirm_c8_gh200b_20260902}
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
plan=${HOLDOUT_PLAN:-$bundle/docs/experiments/qwen38_canonical_sft_holdout15_confirm_plan_20260902.json}
panel=$bundle/docs/experiments/qwen38_canonical_sft_holdout15_confirm_panel_20260902.json
empty=$bundle/docs/experiments/qwen38_canonical_sft_holdout15_confirm_empty_20260902.json
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
adapter=$sweep/arms/sft_lr1e6/checkpoint-4/adapter
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
evaluation=${HOLDOUT_EVALUATION:-qwen38-canonical-sft-holdout15-confirm-20260902}
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
service_name=${HOLDOUT_SERVICE:-arc-gh200b-qwen38-canonical-sft-holdout15-confirm-20260902.service}
expected_plan_sha=${HOLDOUT_EXPECTED_PLAN_SHA:-97927471b4add5366c40005a212cdac7165af30813928b23f02c88e519577160}
arm_timeout=${HOLDOUT_ARM_TIMEOUT:-2640}
arm_deadline=${HOLDOUT_ARM_DEADLINE:-2520}
expected_panel_sha=5208925ad11a8499be39016611ee86cb0b4f6ef116b0c31eb445e96c782b0e48
expected_empty_sha=4f1133e57ba3254db32be13543450ebfbc961460ea7c12866b8127b028afc50c
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_runner_sha=e00939aad422e84fc55c9452770a60a659429575a8031f97324964d3ccccc0c8
expected_protocol_sha=0d7169910a7b7092be70872ad22df65b96dda999f046e6e5833a02d651056a64
expected_harness_sha=e09f137d50507b35c05b899f1cf39bb17648576de787a4f945add2c276ffc386
expected_ensemble_sha=11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7
expected_arc_tools_sha=59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
expected_parse_sha=95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0
expected_adapter_model_sha=6d096659dc36acf8e85db557293d667dcd9a5b2dac87bf945737e5a728046432
expected_adapter_config_sha=a1cf718ffb5b20097b994d64942a1acdd03ad50693db25b92a486ecad2d1617d

production_stopped=false
sampler_pid=
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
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
    sudo docker start "$production" >/dev/null
    for _ in $(seq 1 360); do
      if production_ready; then
        printf 'utc=%s\ncontainer=%s\n' "$(date -u +%FT%TZ)" "$production" >"$root/SERVER_RESTORED"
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
mkdir -p "$root"
(cd "$bundle" && sha256sum -c --quiet STAGE_SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == "$expected_empty_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == "$expected_protocol_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/opencode_arc_runner.py" | awk '{print $1}')" == "$expected_harness_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/nvarc_opencode_ensemble.py" | awk '{print $1}')" == "$expected_ensemble_sha" ]]
[[ "$(sha256sum "$bundle/src/modules/arc_tools.py" | awk '{print $1}')" == "$expected_arc_tools_sha" ]]
[[ "$(sha256sum "$bundle/scripts/arc_eval_parse.py" | awk '{print $1}')" == "$expected_parse_sha" ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == "$expected_adapter_model_sha" ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == "$expected_adapter_config_sha" ]]
[[ -z "$(find "$bundle" -type f -iname '*solutions*' -print -quit)" ]]
python3 -m json.tool "$plan" >/dev/null
python3 -m json.tool "$panel" >/dev/null
python3 -m json.tool "$empty" >/dev/null
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
[[ "$(df --output=avail -B1 "$repo" | tail -1)" -ge 21474836480 ]]

task_ids=$(python3 - "$plan" "$panel" "$empty" "$challenges" <<'PY'
import json,sys
plan,panel,empty,challenges=(json.load(open(path)) for path in sys.argv[1:])
ids=list(map(str,panel['task_ids']))
assert ids==list(map(str,plan['panel']['task_ids']))
assert len(ids)==len(set(ids))==15 and panel['query_count']==25
assert set(empty)==set(ids)
assert sum(len(challenges[task_id]['test']) for task_id in ids)==25
for task_id in ids:
    count=len(challenges[task_id]['test'])
    assert len(empty[task_id])==count
    assert empty[task_id]==[{'attempt_1':[],'attempt_2':[]} for _ in range(count)]
print(','.join(ids))
PY
)
cp "$plan" "$panel" "$empty" "$0" "$root/"

[[ "$(sha256sum "$model/tokenizer.json" | awk '{print $1}')" == 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3 ]]
[[ "$(sha256sum "$model/chat_template.jinja" | awk '{print $1}')" == c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041 ]]
sudo docker run --rm --network none --entrypoint python3 \
  -e PYTHONPATH=/bundle -v "$model:/models/Qwen3.8-27B:ro" \
  -v "$bundle:/bundle:ro" -v "$root:/output" "$image" - <<'PY'
import json
from pathlib import Path
from transformers import AutoTokenizer
from scripts import eval_opencode_precommit_reconcile_arc2 as protocol
from src.modules import opencode_arc_runner as harness
plan=json.loads(Path('/bundle/docs/experiments/qwen38_canonical_sft_holdout15_confirm_plan_20260902.json').read_text())
challenges=json.loads(Path('/bundle/data/arc-agi-2_evaluation_challenges.json').read_text())
tok=AutoTokenizer.from_pretrained('/models/Qwen3.8-27B',local_files_only=True)
rows={}
for task_id in plan['panel']['task_ids']:
    prompt=protocol.SOLVER_PROMPT.rstrip()+'\n\n'+protocol.STRUCTURED_SYNTHESIS_REQUIREMENT
    prompt+=(
        '\n\nSTRICT NO-TEST-EXECUTION MODE: the following test inputs are '
        'visible in this model message only. Do not copy them into workspace '
        'files or execute transform on them. Infer and training-verify one shared '
        'solver; the host will apply it after this agent stops.\n\n'
    )
    prompt+=harness.build_task_user_prompt(challenges[task_id])
    rows[task_id]=len(tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,enable_thinking=True))
maximum=max(rows.values())
assert maximum+32768<65536,(maximum,32768)
Path('/output/context_admission.json').write_text(json.dumps({'status':'PASS','prompt_tokens':rows,'maximum_prompt_tokens':maximum,'output_limit':32768,'context_size':65536,'margin_tokens':65536-maximum-32768},indent=2,sort_keys=True)+'\n')
PY

[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]

nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before_handoff.csv"
# The service user owns root; sudo applies only to Docker socket access.
# shellcheck disable=SC2024
sudo docker inspect "$production" >"$root/production_container.inspect.json"
say 'stopping exact zero-request production server for holdout15 confirmation'
sudo docker stop --timeout 180 "$production" >/dev/null
production_stopped=true
for _ in $(seq 1 180); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] && break
  sleep 2
done
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
printf 'utc=%s\n' "$(date -u +%FT%TZ)" >"$root/HANDOFF_READY"

server=(sudo docker run -d --name "$evaluation" --gpus all --ipc=host --network host
  -v "$model:/models/Qwen3.8-27B:ro" -v "$sweep:/models/sweep:ro" "$image"
  --model /models/Qwen3.8-27B --dtype bfloat16 --served-model-name qwen38-sft-base
  --enable-lora --max-lora-rank 8 --max-loras 1 --max-cpu-loras 1
  --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3 --language-model-only
  --lora-modules sft_lr1e6_s4=/models/sweep/arms/sft_lr1e6/checkpoint-4/adapter)
printf '%q ' "${server[@]}" >"$root/server_command.txt"
printf '\n' >>"$root/server_command.txt"
"${server[@]}" >"$root/server_container.id"
for _ in $(seq 1 600); do
  if [[ "$(sudo docker inspect --format '{{.State.Running}}' "$evaluation" 2>/dev/null || true)" != true ]]; then
    # The service user owns root; sudo applies only to Docker socket access.
    # shellcheck disable=SC2024
    sudo docker logs "$evaluation" >"$root/server.log" 2>&1 || true
    exit 31
  fi
  if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >"$root/server_models.json"
python3 - "$root/server_models.json" <<'PY'
import json,sys
seen={row['id'] for row in json.load(open(sys.argv[1]))['data']}
assert seen=={'qwen38-sft-base','sft_lr1e6_s4'},seen
PY
# The service user owns root; sudo applies only to Docker socket access.
# shellcheck disable=SC2024
sudo docker inspect "$evaluation" >"$root/server_ready.inspect.json"

python3 - "$plan" "$challenges" "$root/c8_admission.json" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib import request
import json,sys,time
plan=json.load(open(sys.argv[1])); challenges=json.load(open(sys.argv[2])); barrier=Barrier(8)
def one(item):
    i,task_id=item; model='qwen38-sft-base' if i%2==0 else 'sft_lr1e6_s4'
    body=json.dumps({'model':model,'messages':[{'role':'user','content':json.dumps(challenges[task_id],separators=(',',':'))}],'max_tokens':64,'temperature':0.0}).encode()
    barrier.wait(); started=time.time()
    req=request.Request('http://127.0.0.1:8000/v1/chat/completions',data=body,headers={'Content-Type':'application/json'})
    with request.urlopen(req,timeout=300) as response: payload=json.load(response)
    return {'task_id':task_id,'model':model,'started_unix':started,'finished_unix':time.time(),'usage':payload.get('usage'),'finish_reason':payload['choices'][0].get('finish_reason')}
with ThreadPoolExecutor(max_workers=8) as pool: rows=list(pool.map(one,enumerate(plan['panel']['task_ids'][:8])))
assert min(row['finished_unix'] for row in rows)>max(row['started_unix'] for row in rows)
Path(sys.argv[3]).write_text(json.dumps({'status':'PASS','concurrency':8,'all_eight_overlapped':True,'rows':rows},indent=2,sort_keys=True)+'\n')
PY

(
  while true; do
    printf '%s,' "$(date +%s.%N)"
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits
    sleep 2
  done
) >"$root/gpu_samples.csv" &
sampler_pid=$!

run_arm() {
  local arm=$1 model_id=$2
  local arm_root=$root/$arm started ended
  [[ ! -e "$arm_root" ]]
  mkdir -p "$arm_root"
  curl -fsS --max-time 10 http://127.0.0.1:8000/metrics >"$arm_root/SERVER_METRICS_BEFORE.prom"
  started=$(date +%s.%N)
  timeout --signal=TERM --kill-after=60 "$arm_timeout" \
    env PYTHONPATH="$bundle" python3 -u "$runner" \
      --challenges "$challenges" --nvarc-submission "$empty" \
      --output "$arm_root/submission.json" --records-output "$arm_root/records.json" \
      --scratch-root "$arm_root/scratch" --base-url http://127.0.0.1:8000 \
      --model-id "$model_id" --opencode-variant xhigh --context-size 65536 \
      --output-limit 32768 --stage-timeout 1200 --max-unmodified-solver-steps 6 \
      --detailed-training-feedback --no-write-rescue-timeout 600 \
      --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
      --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
      --precommit-reasoning-budget 8192 --precommit-output-limit 1 \
      --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
      --final-candidate-reasoning-budget 2048 --airv-mode single \
      --structured-synthesis-prompt --single-code-only --code-only-phase2-prompt \
      --job-order visible-sjf --concurrency 8 \
      --final-buffer-seconds 60 --allowed-task-ids "$task_ids" --prompt-only-test-inputs \
      --opencode-bin /home/ubuntu/.opencode/bin/opencode --bwrap-bin /usr/bin/bwrap \
      --opencode-sandbox --sandbox-network-mode isolated \
      --deadline-seconds "$arm_deadline" >"$arm_root/run.log" 2>&1
  ended=$(date +%s.%N)
  curl -fsS --max-time 10 http://127.0.0.1:8000/metrics >"$arm_root/SERVER_METRICS_AFTER.prom"
  cp --reflink=auto "$arm_root/records.json" "$arm_root/final.records.json"
  python3 - "$arm_root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json,sys
from pathlib import Path
started=float(sys.argv[2]); ended=float(sys.argv[3])
Path(sys.argv[1]).write_text(json.dumps({'started_unix':started,'ended_unix':ended,'wall_seconds':ended-started},indent=2,sort_keys=True)+'\n')
PY
  date -u +%FT%TZ >"$arm_root/COMPLETE"
}

say 'candidate arm first'
run_arm candidate sft_lr1e6_s4
say 'control arm second'
run_arm control qwen38-sft-base

kill "$sampler_pid" >/dev/null 2>&1 || true
wait "$sampler_pid" 2>/dev/null || true
sampler_pid=
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_GENERATION_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$root/$path" | sed "s#  $root/#  #"; done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\nruns=2\ntasks_per_run=15\nqueries_per_run=25\n' "$(date -u +%FT%TZ)" >"$root/REMOTE_GENERATION_COMPLETE"
trap - EXIT INT TERM HUP
say 'matched compact-SFT holdout15 generation complete; production restored'
