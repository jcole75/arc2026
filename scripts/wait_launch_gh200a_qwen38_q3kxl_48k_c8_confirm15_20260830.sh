#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
mixed_preflight=/media/jcole75/8T/arc2026-runs/qwen38_q4_mixedkv_l4_memory_preflight_gh200a_20260830
bundle_remote=/home/ubuntu/arc2026-staged/qwen38-q3kxl-48k-c8-confirm15-20260830
launcher=$bundle_remote/scripts/launch_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh
next_root=/home/ubuntu/arc2026/eval_out/qwen38_q3kxl_48k_c8_confirm15_gh200a_20260830
preflight_unit=arc-gh200a-qwen38-q3kxl-48k-c2-memory-preflight-20260830.service
server_unit=arc-gh200a-qwen38-q3kxl-48k-c8-server-20260830.service
eval_unit=arc-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830.service
container=qwen38-opencode-precommit-fixed-c30
runtime=/home/ubuntu/llama.cpp-fe8156f78-build-bin/llama-server
model=/home/ubuntu/models/qwen38-q3kxl-4ca7207/Qwen3.8-27B-UD-Q3_K_XL.gguf
model_sha=8c2a45ff85e7674ca185ec8eb6cdeab0e617ed9d8018caed0b64380eb2a67a5e
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

rollback() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' '$server_unit' '$preflight_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}

stage=$(mktemp -d /tmp/qwen38-q3kxl-c8-bundle.XXXXXX)
cleanup() { rm -rf -- "$stage"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

say 'waiting for the Q4 65K/c8 q4-KV audit and mixed-KV L4 preflight'
while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
while [[ ! -e "$mixed_preflight/MIXEDKV_PREFLIGHT_COMPLETE" ]]; do sleep 20; done
(cd "$mixed_preflight" && sha256sum -c --quiet SHA256SUMS)

mkdir -p "$stage/scripts" "$stage/src/modules" "$stage/docs/experiments"
cp "$repo/scripts/run_nvarc_opencode_fallback.py" \
  "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" \
  "$repo/scripts/launch_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh" \
  "$stage/scripts/"
cp "$repo/src/modules/arc_tools.py" \
  "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" \
  "$stage/src/modules/"
cp "$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json" \
  "$repo/docs/experiments/qwen38_q3kxl_48k_c8_confirm15_gh200a_plan_20260830.json" \
  "$stage/docs/experiments/"
cp "$repo/eval_out/qwen38_q3kxl_48k_c8_confirm15_dashboard_settings_20260830.json" \
  "$stage/dashboard_settings.json"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$bundle_remote' && mkdir -p '$bundle_remote'"
rsync -a --checksum "$stage/" "$host:$bundle_remote/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS"

say 'handoff: stopping preserved vLLM and running the two-slot L4 memory preflight'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$next_root'
  test \"\$(stat -c %s '$model')\" = 13146393504
  printf '%s  %s\n' '$model_sha' '$model' | sha256sum -c -
  test \"\$(sha256sum '$runtime' | cut -d ' ' -f1)\" = 4a629d7bf8318be98bd31d90624e70ceb68bac9f1059a9856a5e547fd20eb4f0
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker inspect '$container' >'$bundle_remote/PRESERVED_VLLM_INSPECT.json'
  sudo docker stop -t 90 '$container'
  for _ in \$(seq 1 90); do
    if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
    sleep 1
  done
  ! pgrep -af '[V]LLM::EngineCore' | grep -q .
  sudo systemd-run --unit='$preflight_unit' --collect --property=TimeoutStopSec=90 \
    --working-directory=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=LD_LIBRARY_PATH=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    '$runtime' --model '$model' --host 127.0.0.1 --port 8010 --alias qwen38-q3kxl-l4-preflight \
      --ctx-size 98304 --n-gpu-layers 999 --flash-attn on \
      --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
      --threads 4 --parallel 2 --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 \
      --offline --jinja --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
      --reasoning-budget 8192 --no-reasoning-preserve --metrics
"

preflight_ready=false
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8010/health >/dev/null"; then
    preflight_ready=true
    break
  fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$preflight_unit'"; then break; fi
  sleep 10
done
[[ "$preflight_ready" == true ]]

preflight_json=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "python3 - <<'PY'
import json, subprocess, urllib.request
p=json.load(urllib.request.urlopen('http://127.0.0.1:8010/props',timeout=5))
slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
hbm=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
payload={'total_slots':slots,'context_per_slot':ctx,'hbm_used_mib':hbm,'hbm_limit_mib':23000,'passed':slots==2 and ctx==49152 and hbm<=23000}
print(json.dumps(payload,sort_keys=True))
if not payload['passed']:
    raise SystemExit(17)
PY")
printf '%s\n' "$preflight_json" | ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "tee '$bundle_remote/L4_MEMORY_PREFLIGHT.json' >/dev/null"
say "L4 memory preflight passed: $preflight_json"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  sudo systemctl stop '$preflight_unit'
  for _ in \$(seq 1 90); do
    if ! pgrep -af '[l]lama-server.*qwen38-q3kxl-l4-preflight' | grep -q .; then break; fi
    sleep 1
  done
  ! pgrep -af '[l]lama-server.*qwen38-q3kxl-l4-preflight' | grep -q .
  sudo systemd-run --unit='$server_unit' --collect --property=TimeoutStopSec=90 \
    --working-directory=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=LD_LIBRARY_PATH=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    '$runtime' --model '$model' --host 127.0.0.1 --port 8001 --alias qwen38-q3kxl-l4emul-48k-c8 \
      --ctx-size 393216 --n-gpu-layers 999 --flash-attn on \
      --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
      --threads 4 --parallel 8 --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0.0 \
      --offline --jinja --reasoning on --reasoning-format deepseek --reasoning-effort xhigh \
      --reasoning-budget 8192 --no-reasoning-preserve --metrics
"

server_ready=false
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8001/health >/dev/null"; then
    server_ready=true
    break
  fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$server_unit'"; then break; fi
  sleep 10
done
[[ "$server_ready" == true ]]

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8001/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-q3kxl-l4emul-48k-c8
  python3 - <<'PY'
import json, urllib.request
p=json.load(urllib.request.urlopen('http://127.0.0.1:8001/props',timeout=5))
slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx) != (8,49152):
    raise SystemExit(f'bad quality topology: {(slots,ctx)}')
PY
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$next_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  sudo systemctl is-active --quiet '$eval_unit'
  sudo systemctl is-active --quiet '$server_unit'
  test ! -e '$next_root/FAILED'
  pgrep -af '[r]un_nvarc_opencode_fallback.py' | grep -F '$next_root' >/dev/null
"

systemd-run --user --unit=arc-dashboard-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830 --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$next_root/records.json" --final "$next_root/submission.json" \
  --pid "$next_root/evaluator.pid" --scratch-root "$next_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids "$tasks" \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830.html \
  --reference-dashboard /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.json \
  --settings-json "$next_root/dashboard_settings.json" --refresh 15

systemd-run --user --unit=arc-guard-gh200a-qwen38-q3kxl-48k-c8-confirm15-20260830 --collect \
  /bin/bash "$repo/scripts/guard_gh200a_qwen38_q3kxl_48k_c8_confirm15_20260830.sh"

trap - ERR
say "launched $eval_unit with $server_unit on $host"
