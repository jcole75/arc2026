#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
baseline=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_4replica_c4_dev15_gh200b_20260830
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_native_specdecode_easy4_quality_gate_gh200b_20260830
bundle_name=qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_20260830
eval_unit=arc-gh200b-qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830.service
dashboard_unit=arc-dashboard-gh200b-qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830.service
finalizer_unit=arc-local-finalize-gh200b-qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830.service
launcher=$remote_bundle/scripts/launch_gh200b_qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_20260830.sh
container=qwen38-nvfp4-opencode-taskgroup-c30
runtime_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/build-allquants-sm90/bin
runtime=$runtime_dir/llama-server
build_receipt=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/BUILD_RECEIPT.json
model=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c
archive=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_20260830

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
resources_mutated=false
rollback() {
  [[ "$resources_mutated" == true ]] || return 0
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' arc-gh200b-qwen38-q4-skill-rescue-l4replica-{1,2,3,4}-20260830.service 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}
tmp=$(mktemp -d /tmp/qwen38-q4-4replica-skill-rescue-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments"
rsync -a --checksum "$host:$build_receipt" "$tmp/BUILD_RECEIPT.json"
python3 - "$tmp/BUILD_RECEIPT.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); a=p.get('artifacts') or {}
if p.get('source_commit')!='fe8156f789011f6ea0baf6917ea09f88b89d9554' or not p.get('ggml_cuda_fa_all_quants'): raise SystemExit('bad build receipt')
if not any(v.get('sha256')=='c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81' for v in a.values()): raise SystemExit('server hash absent')
if not any(v.get('sha256')=='dc10862b9b6b691727b6fa5696fca74d6d8509c4a10fcf0ba27148936a1aa064' for v in a.values()): raise SystemExit('CUDA library hash absent')
PY
cp "$repo/scripts/run_nvarc_opencode_fallback.py" "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" \
  "$repo/scripts/launch_gh200b_qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_20260830.sh" "$tmp/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
cp "$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json" \
  "$repo/docs/experiments/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_plan_20260830.json" "$tmp/docs/experiments/"
cp "$repo/eval_out/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_dashboard_settings_20260830.json" "$tmp/dashboard_settings.json"
python3 - "$tmp" <<'PY'
import hashlib,importlib.util,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); plan=json.loads((root/'docs/experiments/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_plan_20260830.json').read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
expected=plan['source_contract']
for key,path in [('runner_sha256',root/'scripts/run_nvarc_opencode_fallback.py'),('protocol_sha256',root/'scripts/eval_opencode_precommit_reconcile_arc2.py'),('opencode_runner_sha256',root/'src/modules/opencode_arc_runner.py')]:
    if sha(path)!=expected[key]: raise SystemExit(f'{key} mismatch')
s=importlib.util.spec_from_file_location('protocol',root/'scripts/eval_opencode_precommit_reconcile_arc2.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
if m.ARC2_AGENT_SKILL_VERSION!=plan['agent']['arc2_agent_skill_version'] or m.ARC2_AGENT_SKILL_SHA256!=plan['agent']['arc2_agent_skill_sha256']: raise SystemExit('skill contract mismatch')
PY
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$remote_bundle' && test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
say 'structured-rescue bundle staged; waiting for baseline and speculative-decoding queue'

for dependency in "$baseline" "$predecessor"; do
  while [[ ! -e "$dependency/AUDIT_COMPLETE" ]]; do sleep 20; done
  (cd "$dependency" && sha256sum -c --quiet SHA256SUMS)
done

say 'starting four independent frozen Q4 replicas for structured-rescue arm'
resources_mutated=true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  test \"\$(sha256sum '$model' | awk '{print \$1}')\" = bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
  test \"\$(sha256sum '$runtime' | awk '{print \$1}')\" = c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81
  test \"\$(sha256sum '$runtime_dir/libggml-cuda.so.0.20.2' | awk '{print \$1}')\" = dc10862b9b6b691727b6fa5696fca74d6d8509c4a10fcf0ba27148936a1aa064
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker stop -t 90 '$container'
  for _ in \$(seq 1 90); do if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi; sleep 1; done
  ! pgrep -af '[V]LLM::EngineCore' | grep -q .
  for idx in 1 2 3 4; do
    port=\$((8000+idx))
    sudo systemd-run --unit=arc-gh200b-qwen38-q4-skill-rescue-l4replica-\${idx}-20260830.service --collect --property=TimeoutStopSec=90 \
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
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:$port/health >/dev/null"; then ready=true; break; fi
    sleep 10
  done
  [[ "$ready" == true ]]
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  python3 - <<'PY'
import json,urllib.request
for port in (8001,8002,8003,8004):
    p=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/props',timeout=5))
    slots=int(p.get('total_slots') or p.get('n_parallel') or 0); ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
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
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830.html \
  --settings-json "$remote_root/dashboard_settings.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200b_qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_20260830.sh"
trap - ERR
say "launched $eval_unit behind audited speed gates"
