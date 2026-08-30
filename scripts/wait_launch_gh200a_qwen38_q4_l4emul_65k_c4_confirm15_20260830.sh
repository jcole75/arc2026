#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.50.245
predecessor_archive=/media/jcole75/8T/arc2026-runs/qwen38_27b_nvfp4_codeonly_phase2_stage1200_dev15_c8_gh200a_20260830
bundle=/home/ubuntu/arc2026-staged/qwen38-q4-l4emul-65k-c4-confirm15-20260830
launcher=$bundle/scripts/launch_gh200a_qwen38_q4_l4emul_65k_c4_confirm15_20260830.sh
next_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
server_unit=arc-gh200a-qwen38-q4-l4emul-65k-c4-server-20260830.service
eval_unit=arc-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.service
container=qwen38-opencode-precommit-fixed-c30
runtime=/home/ubuntu/llama.cpp-fe8156f78-build-bin/llama-server

while [[ ! -e "$predecessor_archive/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor_archive" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  rollback_vllm() {
    sudo systemctl stop '$server_unit' 2>/dev/null || true
    sudo docker start '$container' >/dev/null 2>&1 || true
  }
  trap rollback_vllm ERR
  test ! -e '$next_root'
  (cd '$bundle' && sha256sum -c SHA256SUMS >/dev/null)
  test \"\$(sha256sum /home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf | awk '{print \$1}')\" = bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
  test \"\$(sha256sum '$runtime' | awk '{print \$1}')\" = 4a629d7bf8318be98bd31d90624e70ceb68bac9f1059a9856a5e547fd20eb4f0
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker inspect '$container' >'$bundle/PRESERVED_VLLM_INSPECT.json'
  sudo docker stop -t 90 '$container'
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = false
  engine_gone=false
  for _ in \$(seq 1 90); do
    if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then engine_gone=true; break; fi
    sleep 1
  done
  test \"\$engine_gone\" = true
  sudo systemd-run --unit='$server_unit' --collect --property=TimeoutStopSec=90 \
    --working-directory=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    --setenv=CUDA_VISIBLE_DEVICES=0 \
    --setenv=LD_LIBRARY_PATH=/home/ubuntu/llama.cpp-fe8156f78-build-bin \
    '$runtime' \
      --model /home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf \
      --host 127.0.0.1 --port 8001 --alias qwen38-q4-l4emul-65k-c4 \
      --ctx-size 262144 --n-gpu-layers 999 --flash-attn on \
      --cache-type-k q8_0 --cache-type-v q8_0 \
      --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 4 \
      --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
      --repeat-penalty 1.0 --presence-penalty 0.0 \
      --offline --jinja --reasoning on --reasoning-format deepseek \
      --reasoning-effort xhigh --reasoning-budget 8192 \
      --no-reasoning-preserve --metrics
  trap - ERR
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
if [[ "$server_ready" != true ]]; then
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  echo 'Q4 65K/c4 server failed readiness; restored preserved vLLM container' >&2
  exit 14
fi

if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8001/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-q4-l4emul-65k-c4
  python3 - <<'PY'
import json, urllib.request
p=json.load(urllib.request.urlopen('http://127.0.0.1:8001/props',timeout=5))
slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
if slots != 4 or ctx != 65536:
    raise SystemExit(f'bad server topology total_slots={slots} n_ctx={ctx}')
PY
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"; then
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl stop '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null"
  echo 'Q4 65K/c4 evaluator launch preflight failed; restored preserved vLLM container' >&2
  exit 15
fi

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$next_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  sudo systemctl is-active --quiet '$eval_unit'
  sudo systemctl is-active --quiet '$server_unit'
  test ! -e '$next_root/FAILED'
  pgrep -af '[r]un_nvarc_opencode_fallback.py' | grep -F '$next_root' >/dev/null
"
systemd-run --user --unit=arc-dashboard-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830 --collect \
  /home/jcole75/arc2026/.venv/bin/python /home/jcole75/arc2026/scripts/watch_arc_taskgroup_dashboard.py \
  --host "$host" --records "$next_root/records.json" --final "$next_root/submission.json" \
  --pid "$next_root/evaluator.pid" --scratch-root "$next_root/scratch" \
  --challenges /home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --solutions /home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json \
  --task-ids 221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14 \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.html \
  --settings-json "$next_root/dashboard_settings.json" --refresh 15
printf 'launched %s with %s on %s\n' "$eval_unit" "$server_unit" "$host"
