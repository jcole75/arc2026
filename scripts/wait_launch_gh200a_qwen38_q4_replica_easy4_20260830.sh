#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
bundle_name=qwen38-q4-replica-easy4-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_q8kv_65k_4replica_easy4_gh200a_20260830
eval_unit=arc-gh200a-qwen38-q4-replica-easy4-20260830.service
dashboard_unit=arc-dashboard-gh200a-qwen38-q4-replica-easy4-20260830.service
finalizer_unit=arc-local-finalize-gh200a-qwen38-q4-replica-easy4-20260830.service
launcher=$remote_bundle/scripts/launch_gh200a_qwen38_q4_replica_easy4_20260830.sh
container=qwen38-opencode-precommit-fixed-c30
runtime_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/build-allquants-sm90/bin
runtime=$runtime_dir/llama-server
build_receipt=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/BUILD_RECEIPT.json
model=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
tasks=16b78196,16de56c4,36a08778,4a21e3da
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_4replica_easy4_gh200a_20260830

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
resources_mutated=false
rollback() {
  [[ "$resources_mutated" == true ]] || return 0
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' arc-gh200a-qwen38-q4-easy4-l4replica-{1,2,3,4}-20260830.service 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}
tmp=$(mktemp -d /tmp/qwen38-q4-replica-easy4-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments"
rsync -a --checksum "$host:$build_receipt" "$tmp/BUILD_RECEIPT.json"
python3 - "$tmp/BUILD_RECEIPT.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); a=p.get('artifacts') or {}
if p.get('source_commit')!='fe8156f789011f6ea0baf6917ea09f88b89d9554' or not p.get('ggml_cuda_fa_all_quants'):
    raise SystemExit('bad build receipt')
if not any(v.get('sha256')=='c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81' for v in a.values()):
    raise SystemExit('server hash absent')
PY
cp "$repo/scripts/run_nvarc_opencode_fallback.py" "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" \
  "$repo/scripts/launch_gh200a_qwen38_q4_replica_easy4_20260830.sh" "$tmp/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
cp "$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_panel_20260830.json" \
  "$repo/docs/experiments/qwen38_q4_replica_easy4_gh200a_plan_20260830.json" "$tmp/docs/experiments/"
cp "$repo/eval_out/qwen38_q4_replica_easy4_gh200a_dashboard_settings_20260830.json" "$tmp/dashboard_settings.json"
python3 - "$tmp" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
plan=json.loads((root/'docs/experiments/qwen38_q4_replica_easy4_gh200a_plan_20260830.json').read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
expected=plan['source_contract']
checks={
    'runner_sha256': root/'scripts/run_nvarc_opencode_fallback.py',
    'protocol_sha256': root/'scripts/eval_opencode_precommit_reconcile_arc2.py',
    'ensemble_sha256': root/'src/modules/nvarc_opencode_ensemble.py',
    'opencode_runner_sha256': root/'src/modules/opencode_arc_runner.py',
}
for key, path in checks.items():
    if sha(path)!=expected[key]:
        raise SystemExit(f'{key} mismatch')
PY
manifest=$(mktemp)
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$tmp/SHA256SUMS"
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say 'starting four independent frozen Q4/Q8-KV one-slot 65K replicas on GH200A'
resources_mutated=true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  test \"\$(sha256sum '$runtime' | awk '{print \$1}')\" = c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81
  test \"\$(git -C /home/ubuntu/llama.cpp-fe8156f78-source-allquants rev-parse HEAD)\" = fe8156f789011f6ea0baf6917ea09f88b89d9554
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker inspect '$container' >'$remote_bundle/PRESERVED_VLLM_INSPECT.json'
  sudo docker stop -t 90 '$container'
  for _ in \$(seq 1 90); do if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi; sleep 1; done
  ! pgrep -af '[V]LLM::EngineCore' | grep -q .
  for idx in 1 2 3 4; do
    port=\$((8000+idx))
    sudo systemd-run --unit=arc-gh200a-qwen38-q4-easy4-l4replica-\${idx}-20260830.service --collect --property=TimeoutStopSec=90 \
      --working-directory='$runtime_dir' --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=LD_LIBRARY_PATH='$runtime_dir' \
      '$runtime' --model '$model' --host 127.0.0.1 --port \$port --alias qwen38-q4-q8kv-65k-l4replica \
        --ctx-size 65536 --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
        --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 1 --cont-batching \
        --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
        --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --reasoning on \
        --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 \
        --no-reasoning-preserve --metrics
  done
"
for port in 8001 8002 8003 8004; do
  ready=false
  for _ in $(seq 1 180); do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:$port/health >/dev/null"; then
      ready=true
      break
    fi
    sleep 10
  done
  [[ "$ready" == true ]]
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  python3 - <<'PY'
import json,urllib.request
for port in (8001,8002,8003,8004):
    p=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/props',timeout=5))
    slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
    ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
    if (slots,ctx)!=(1,65536): raise SystemExit(f'bad topology on {port}: {(slots,ctx)}')
PY
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$eval_unit'; test ! -e '$remote_root/FAILED'"

systemd-run --user --unit="$dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_root/records.json" --final "$remote_root/submission.json" \
  --pid "$remote_root/evaluator.pid" --scratch-root "$remote_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids "$tasks" \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-replica-easy4-20260830.html \
  --settings-json "$remote_root/dashboard_settings.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200a_qwen38_q4_replica_easy4_20260830.sh"
trap - ERR
say "launched $eval_unit with four independent replicas on $host"
