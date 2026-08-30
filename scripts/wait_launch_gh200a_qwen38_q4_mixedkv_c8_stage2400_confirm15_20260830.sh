#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_q3kxl_48k_c8_confirm15_gh200a_20260830
preflight=/media/jcole75/8T/arc2026-runs/qwen38_q4_mixedkv_l4_memory_preflight_gh200a_20260830
q8_reference=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c4_confirm15_gh200a_20260830
q4_reference=/media/jcole75/8T/arc2026-runs/qwen38_q4_l4emul_65k_c8_q4kv_confirm15_gh200a_20260830
bundle_remote=/home/ubuntu/arc2026-staged/qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830
launcher=$bundle_remote/scripts/launch_gh200a_qwen38_q4_mixedkv_c8_stage2400_confirm15_20260830.sh
next_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_mixedkv_c8_stage2400_confirm15_gh200a_20260830
server_unit=arc-gh200a-qwen38-q4-mixedkv-c8-stage2400-server-20260830.service
eval_unit=arc-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830.service
container=qwen38-opencode-precommit-fixed-c30
runtime_dir=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/build-allquants-sm90/bin
runtime=$runtime_dir/llama-server
build_receipt=/home/ubuntu/llama.cpp-fe8156f78-source-allquants/BUILD_RECEIPT.json
model=/home/ubuntu/models/qwen38/Qwen3.8-27B-UD-Q4_K_XL.gguf
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
rollback() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' '$server_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}
stage=$(mktemp -d /tmp/qwen38-q4-mixedkv-c8-stage2400-bundle.XXXXXX)
cleanup() { rm -rf -- "$stage"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

say 'waiting for A Q3 audit, mixed-KV preflight/references, and exact A all-quant build'
while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
while [[ ! -e "$preflight/MIXEDKV_PREFLIGHT_COMPLETE" ]]; do sleep 20; done
(cd "$preflight" && sha256sum -c --quiet SHA256SUMS)
while [[ ! -e "$q8_reference/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$q8_reference" && sha256sum -c --quiet SHA256SUMS)
while [[ ! -e "$q4_reference/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$q4_reference" && sha256sum -c --quiet SHA256SUMS)
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$build_receipt'"; do sleep 20; done

a_selected=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["selected_context_per_slot"] or 0))' "$preflight/summary.json")
case "$a_selected" in 65536|61440|57344) ;; *) echo "mixed-KV preflight selected no valid context: $a_selected" >&2; exit 17;; esac
selected=$a_selected
if (( selected > 61440 )); then selected=61440; fi
python3 - "$preflight/summary.json" "$stage/MIXEDKV_SELECTED.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); preflight_selected=int(p.get('selected_context_per_slot') or 0)
selected=min(preflight_selected,61440)
if selected not in (61440,57344): raise SystemExit('invalid production-safe selected context')
json.dump({'protocol':'qwen38-q4-mixedkv-selection-v2','selected_context_per_slot':selected,'preflight_selected_context_per_slot':preflight_selected,'production_safety_cap':61440,'source_summary_sha256':__import__('hashlib').sha256(open(sys.argv[1],'rb').read()).hexdigest()},open(sys.argv[2],'w'),indent=2,sort_keys=True)
PY

mkdir -p "$stage/scripts" "$stage/src/modules" "$stage/docs/experiments"
rsync -a --checksum "$host:$build_receipt" "$stage/BUILD_RECEIPT.json"
python3 - "$stage/BUILD_RECEIPT.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); a=p.get('artifacts') or {}
if p.get('source_commit')!='fe8156f789011f6ea0baf6917ea09f88b89d9554' or not p.get('ggml_cuda_fa_all_quants'): raise SystemExit('bad build receipt')
if not any(v.get('sha256')=='c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81' for v in a.values()): raise SystemExit('server hash absent')
if not any(v.get('sha256')=='02ae10a95cfad81ab1abf1c83ff9599f06edd9bd446f49689a8a60b75ceeb67a' for v in a.values()): raise SystemExit('CUDA library hash absent')
PY
cp "$repo/scripts/run_nvarc_opencode_fallback.py" "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" "$repo/scripts/launch_gh200a_qwen38_q4_mixedkv_c8_stage2400_confirm15_20260830.sh" \
  "$stage/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$stage/src/modules/"
cp "$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json" \
  "$repo/docs/experiments/qwen38_q4_mixedkv_c8_stage2400_confirm15_gh200a_plan_20260830.json" \
  "$stage/docs/experiments/"
cp "$repo/eval_out/qwen38_q4_mixedkv_c8_stage2400_confirm15_dashboard_settings_20260830.json" "$stage/dashboard_settings.json"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$bundle_remote' && mkdir -p '$bundle_remote'"
rsync -a --checksum "$stage/" "$host:$bundle_remote/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS"

say "handoff: starting mixed-KV c8 quality server at ${selected} tokens per slot"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$next_root'
  test \"\$(sha256sum '$model' | cut -d ' ' -f1)\" = bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
  test \"\$(sha256sum '$runtime' | cut -d ' ' -f1)\" = c11bba686a29e1e265240e4c92a33a72a8d0f412760202ad18dc7e552e171e81
  test \"\$(sha256sum '$runtime_dir/libggml-cuda.so.0.20.2' | cut -d ' ' -f1)\" = 02ae10a95cfad81ab1abf1c83ff9599f06edd9bd446f49689a8a60b75ceeb67a
  test \"\$(git -C /home/ubuntu/llama.cpp-fe8156f78-source-allquants rev-parse HEAD)\" = fe8156f789011f6ea0baf6917ea09f88b89d9554
  grep -qx 'GGML_CUDA_FA_ALL_QUANTS:BOOL=ON' /home/ubuntu/llama.cpp-fe8156f78-source-allquants/build-allquants-sm90/CMakeCache.txt
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo docker inspect '$container' >'$bundle_remote/PRESERVED_VLLM_INSPECT.json'
  sudo docker stop -t 90 '$container'
  for _ in \$(seq 1 90); do if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi; sleep 1; done
  ! pgrep -af '[V]LLM::EngineCore' | grep -q .
  sudo systemd-run --unit='$server_unit' --collect --property=TimeoutStopSec=90 \
    --working-directory='$runtime_dir' --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=LD_LIBRARY_PATH='$runtime_dir' \
    '$runtime' --model '$model' --host 127.0.0.1 --port 8001 --alias qwen38-q4-mixedkv-c8-stage2400 \
      --ctx-size '$((selected*8))' --n-gpu-layers 999 --flash-attn on --cache-type-k q8_0 --cache-type-v q4_0 \
      --batch-size 2048 --ubatch-size 512 --threads 4 --parallel 8 --cont-batching \
      --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
      --repeat-penalty 1.0 --presence-penalty 0.0 --offline --jinja --reasoning on \
      --reasoning-format deepseek --reasoning-effort xhigh --reasoning-budget 8192 \
      --no-reasoning-preserve --metrics
"
ready=false
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "curl -fsS --max-time 5 http://127.0.0.1:8001/health >/dev/null"; then ready=true; break; fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$server_unit'"; then break; fi
  sleep 10
done
[[ "$ready" == true ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  python3 - '$selected' <<'PY'
import json,sys,urllib.request
expected=int(sys.argv[1]); p=json.load(urllib.request.urlopen('http://127.0.0.1:8001/props',timeout=5))
slots=int(p.get('total_slots') or p.get('n_parallel') or 0); ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx)!=(8,expected): raise SystemExit(f'bad topology: {(slots,ctx)}')
PY
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$next_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$eval_unit'; sudo systemctl is-active --quiet '$server_unit'; test ! -e '$next_root/FAILED'"

systemd-run --user --unit=arc-dashboard-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830 --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$next_root/records.json" --final "$next_root/submission.json" --pid "$next_root/evaluator.pid" \
  --scratch-root "$next_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids "$tasks" --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830.html \
  --reference-dashboard /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-l4emul-65k-c4-confirm15-20260830.json \
  --settings-json "$next_root/dashboard_settings.json" --refresh 15

systemd-run --user --unit=arc-guard-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830 --collect \
  /bin/bash "$repo/scripts/guard_gh200a_qwen38_q4_mixedkv_c8_stage2400_confirm15_20260830.sh"

trap - ERR
say "launched $eval_unit with $server_unit on $host"
