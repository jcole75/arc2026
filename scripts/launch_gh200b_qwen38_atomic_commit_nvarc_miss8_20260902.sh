#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-atomic-commit-nvarc-miss8-20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_atomic_commit_nvarc_miss8_c8_gh200b_20260902
model=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
plan=$bundle/docs/experiments/qwen38_atomic_commit_nvarc_miss8_plan_20260902.json
panel=$bundle/docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_panel_20260902.json
empty=$bundle/docs/experiments/qwen38_atomic_commit_nvarc_miss8_empty_baseline_20260902.json
challenges=$bundle/data/arc-agi-1-5_eval_set_100_hard_challenges.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
runtime=$bundle/runtime/opencode-node-modules
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
image=vllm/vllm-openai:v0.27.1
image_id=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
service_name=arc-gh200b-qwen38-atomic-commit-nvarc-miss8-20260902.service
expected_plan_sha=06a30747abe210387bdcdaa81eaea56b6cc5afcd00f86ef60014e396657f733f
expected_panel_sha=75f766bab1d340583cd1801620b1b780b89463b6fa5b558ff3a9eba5f98bec91
expected_empty_sha=8fbd900723c7650b9c4cb4e636b88f81f82389b128276712430a98e40565b7d4
expected_challenges_sha=eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014
expected_runner_sha=13770c362cd0fb78fb574a5bfe05dca5132d3718ec46a7af9344bdc2fe965186
expected_protocol_sha=dc686a6d833072c4969c8767d0984ae74255fc2bb9c7297ef3b3652394f4d598
expected_harness_sha=ea75d0c367a48bd4d9978536ccdc9ffb3028960ea7eca56d3b020b4efef27810
expected_ensemble_sha=11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7
expected_arc_tools_sha=59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
expected_parse_sha=95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0

sampler_pid=
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
production_ready() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
    [[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
}
wait_for_idle() {
  local metrics
  for _ in $(seq 1 120); do
    if production_ready; then
      metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
      if [[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]; then
        return 0
      fi
    fi
    sleep 2
  done
  return 1
}
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" >/dev/null 2>&1 || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  if [[ -d "$root" ]]; then
    if wait_for_idle; then
      printf 'utc=%s\ncontainer=%s\nstatus=healthy_idle\n' \
        "$(date -u +%FT%TZ)" "$production" >"$root/SERVER_PRESERVED"
    else
      rc=97
    fi
    if [[ $rc -ne 0 ]]; then
      printf 'utc=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED"
    fi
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
[[ -d "$runtime/@opencode-ai/plugin" && -d "$runtime/zod" ]]
[[ -f "$bundle/runtime/package.json" && -f "$bundle/runtime/package-lock.json" ]]
[[ -z "$(find "$bundle" -type f -iname '*solutions*' -print -quit)" ]]
python3 -m json.tool "$plan" >/dev/null
python3 -m json.tool "$panel" >/dev/null
python3 -m json.tool "$empty" >/dev/null
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
[[ "$(df --output=avail -B1 "$root" | tail -1)" -ge 21474836480 ]]

task_ids=$(python3 - "$plan" "$panel" "$empty" "$challenges" <<'PY'
import json,sys
plan,panel,empty,challenges=(json.load(open(p)) for p in sys.argv[1:])
ids=list(map(str,panel['task_ids']))
assert ids==list(map(str,plan['panel']['task_ids']))
assert len(ids)==len(set(ids))==8 and panel['query_count']==8
assert set(empty)==set(ids)
for task_id in ids:
    assert len(challenges[task_id]['train'])==4
    assert len(challenges[task_id]['test'])==1
    assert empty[task_id]==[{'attempt_1':[],'attempt_2':[]}]
print(','.join(ids))
PY
)
cp "$plan" "$panel" "$empty" "$bundle/STAGE_SHA256SUMS" "$0" "$root/"

[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(sudo docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]]
production_ready
wait_for_idle
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]
mapfile -t gpu_pids < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')
[[ ${#gpu_pids[@]} -eq 1 ]]

# The service user owns root; sudo applies only to Docker socket access.
# shellcheck disable=SC2024
sudo docker inspect "$production" >"$root/production_container.inspect.json"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/gpu_before.csv"

sudo docker run --rm --network none --entrypoint python3 \
  -e PYTHONPATH=/bundle -v "$model:/models/Qwen3.8-27B:ro" \
  -v "$bundle:/bundle:ro" -v "$root:/output" "$image" - <<'PY'
import json
from pathlib import Path
from transformers import AutoTokenizer
from scripts import eval_opencode_precommit_reconcile_arc2 as protocol
from src.modules import opencode_arc_runner as harness
plan=json.loads(Path('/bundle/docs/experiments/qwen38_atomic_commit_nvarc_miss8_plan_20260902.json').read_text())
challenges=json.loads(Path('/bundle/data/arc-agi-1-5_eval_set_100_hard_challenges.json').read_text())
tok=AutoTokenizer.from_pretrained('/models/Qwen3.8-27B',local_files_only=True)
rows={}
for arm in ('control','candidate'):
    rows[arm]={}
    for task_id in plan['panel']['task_ids']:
        prompt=protocol.solver_prompt(protocol.SOLVER_PROMPT, type('A',(),{'solver_use_precommit_reasoning':False,'solver_tool_first':False,'structured_synthesis_prompt':True,'wikiskill_process_addendum_text':None})())
        prompt+=(
            '\n\nSTRICT NO-TEST-EXECUTION MODE: the following test inputs are visible in this model message only. '
            'Do not copy them into workspace files or execute transform on them. Infer and training-verify one shared '
            'solver; the host will apply it after this agent stops.\n\n'
        )+harness.build_task_user_prompt(challenges[task_id])
        if arm=='candidate': prompt+='\n\n'+protocol.ATOMIC_COMMIT_PROMPT_ADDENDUM
        rows[arm][task_id]=len(tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,enable_thinking=True))
maximum=max(value for arm in rows.values() for value in arm.values())
assert maximum+32768<65536,(maximum,32768)
Path('/output/context_admission.json').write_text(json.dumps({'status':'PASS','prompt_tokens':rows,'maximum_prompt_tokens':maximum,'output_limit':32768,'context_size':65536,'margin_tokens':65536-maximum-32768},indent=2,sort_keys=True)+'\n')
PY

python3 - "$plan" "$challenges" "$root/c8_admission.json" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib import request
import json,sys,time
plan=json.load(open(sys.argv[1])); challenges=json.load(open(sys.argv[2])); barrier=Barrier(8)
def one(item):
    _,task_id=item
    prompt=json.dumps(challenges[task_id],separators=(',',':'))
    body=json.dumps({'model':'qwen38-nvfp4','messages':[{'role':'user','content':prompt}],
                     'max_tokens':64,'temperature':0.0}).encode()
    barrier.wait(); started=time.time()
    req=request.Request('http://127.0.0.1:8000/v1/chat/completions',data=body,
                        headers={'Content-Type':'application/json'})
    with request.urlopen(req,timeout=300) as response: payload=json.load(response)
    return {'task_id':task_id,'started_unix':started,'finished_unix':time.time(),
            'usage':payload.get('usage'),'finish_reason':payload['choices'][0].get('finish_reason')}
with ThreadPoolExecutor(max_workers=8) as pool: rows=list(pool.map(one,enumerate(plan['panel']['task_ids'])))
assert min(r['finished_unix'] for r in rows)>max(r['started_unix'] for r in rows)
Path(sys.argv[3]).write_text(json.dumps({'status':'PASS','concurrency':8,'all_eight_overlapped':True,'rows':rows},indent=2,sort_keys=True)+'\n')
PY
wait_for_idle

(
  while true; do
    printf '%s,' "$(date +%s.%N)"
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits
    sleep 2
  done
) >"$root/gpu_samples.csv" &
sampler_pid=$!

run_arm() {
  local replicate=$1 arm=$2
  local arm_root=$root/replicate${replicate}_${arm} started ended
  [[ ! -e "$arm_root" ]]
  mkdir -p "$arm_root"
  started=$(date +%s.%N)
  command=(timeout --signal=TERM --kill-after=60 1440 env PYTHONPATH="$bundle" python3 -u "$runner"
    --challenges "$challenges" --nvarc-submission "$empty"
    --output "$arm_root/submission.json" --records-output "$arm_root/records.json"
    --scratch-root "$arm_root/scratch" --base-url http://127.0.0.1:8000
    --model-id qwen38-nvfp4 --opencode-variant xhigh --context-size 65536
    --output-limit 32768 --stage-timeout 1200 --max-unmodified-solver-steps 6
    --detailed-training-feedback --no-write-rescue-timeout 600
    --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8
    --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1
    --precommit-reasoning-budget 8192 --precommit-output-limit 1
    --direct-output-limit 8192 --direct-candidate-output-limit 12288
    --final-candidate-reasoning-budget 2048 --airv-mode single
    --structured-synthesis-prompt --single-code-only --code-only-phase2-prompt
    --job-order visible-sjf --concurrency 8 --deadline-seconds 1320
    --final-buffer-seconds 60 --allowed-task-ids "$task_ids" --prompt-only-test-inputs
    --opencode-bin /home/ubuntu/.opencode/bin/opencode --bwrap-bin /usr/bin/bwrap
    --opencode-sandbox --sandbox-network-mode isolated)
  if [[ "$arm" == candidate ]]; then
    command+=(--atomic-commit-tool --atomic-tool-runtime-node-modules "$runtime" --stop-on-training-pass)
  fi
  printf '%q ' "${command[@]}" >"$arm_root/command.txt"; printf '\n' >>"$arm_root/command.txt"
  "${command[@]}" >"$arm_root/run.log" 2>&1
  ended=$(date +%s.%N)
  cp --reflink=auto "$arm_root/records.json" "$arm_root/final.records.json"
  python3 - "$arm_root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json,sys
from pathlib import Path
s=float(sys.argv[2]); e=float(sys.argv[3])
Path(sys.argv[1]).write_text(json.dumps({'started_unix':s,'ended_unix':e,'wall_seconds':e-s},indent=2,sort_keys=True)+'\n')
PY
  date -u +%FT%TZ >"$arm_root/COMPLETE"
  wait_for_idle
}

say 'replicate0 control then candidate'
run_arm 0 control
run_arm 0 candidate
say 'replicate1 candidate then control'
run_arm 1 candidate
run_arm 1 control

kill "$sampler_pid" >/dev/null 2>&1 || true
wait "$sampler_pid" 2>/dev/null || true
sampler_pid=
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
wait_for_idle
printf 'utc=%s\ncontainer=%s\nstatus=healthy_idle\n' \
  "$(date -u +%FT%TZ)" "$production" >"$root/SERVER_PRESERVED"
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_GENERATION_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$root/$path" | sed "s#  $root/#  #"; done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\nruns=4\ntasks_per_run=8\n' "$(date -u +%FT%TZ)" >"$root/REMOTE_GENERATION_COMPLETE"
trap - EXIT INT TERM HUP
say 'matched atomic OpenCode generation complete; production server preserved'
