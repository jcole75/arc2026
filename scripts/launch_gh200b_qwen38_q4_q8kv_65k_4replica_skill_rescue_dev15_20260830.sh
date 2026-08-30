#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-20260830
repo=/home/ubuntu/arc2026
root=$repo/eval_out/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_20260830
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
protocol=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
panel=$bundle/docs/experiments/arc2_holdout30_label_free_panels_v1.json
plan=$bundle/docs/experiments/qwen38_q4_q8kv_65k_4replica_skill_rescue_dev15_gh200b_plan_20260830.json
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c
urls=http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 1
fi

mkdir -p "$root/server_props_start"
cp "$plan" "$root/plan.json"
cp "$bundle/dashboard_settings.json" "$root/dashboard_settings.json"
cp "$bundle/BUILD_RECEIPT.json" "$root/BUILD_RECEIPT.json"
for port in 8001 8002 8003 8004; do
  curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null
  [[ "$(curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-q4-q8kv-65k-l4replica ]]
  curl -fsS --max-time 5 "http://127.0.0.1:$port/props" >"$root/server_props_start/$port.json"
  python3 - "$root/server_props_start/$port.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
if (slots,ctx)!=(1,65536): raise SystemExit(f'bad replica topology: {(slots,ctx)}')
PY
done
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-q4-q8kv-65k-4replica-skill-rescue-dev15-v1\n'
  printf 'tasks=%s\nreplicas=4\nparallel_per_replica=1\ncontext_per_replica=65536\n' "$tasks"
  printf 'cache_type_k=q8_0\ncache_type_v=q8_0\nmtp_draft_tokens=2\nconcurrency=4\n'
  printf 'structured_synthesis_prompt=true\nsolver_tool_first=true\ndetailed_training_feedback=true\n'
  printf 'max_unmodified_solver_steps=6\nno_write_rescue_timeout=600\nno_write_rescue_max_steps=8\n'
  printf 'stage_timeout=1800\ndeadline_seconds=10800\nstop_on_training_pass=true\n'
  printf 'prompt_only_test_inputs=true\nsandbox_network_mode=isolated\n'
  PYTHONPATH="$bundle" python3 - "$protocol" <<'PY'
import importlib.util,json,sys
s=importlib.util.spec_from_file_location('protocol',sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('arc2_agent_skill='+json.dumps({'version':m.ARC2_AGENT_SKILL_VERSION,'sha256':m.ARC2_AGENT_SKILL_SHA256},sort_keys=True))
PY
  sha256sum "$challenges" "$nvarc" "$runner" "$protocol" "$panel" "$plan" "$root/BUILD_RECEIPT.json"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

set +e
timeout --signal=TERM --kill-after=60 11100 env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" --nvarc-submission "$nvarc" \
  --output "$root/submission.json" --records-output "$root/records.json" \
  --scratch-root "$root/scratch" --base-urls "$urls" \
  --model-id qwen38-q4-q8kv-65k-l4replica \
  --opencode-variant xhigh --progressive-repair-opencode-variant xhigh \
  --context-size 65536 --output-limit 32768 --stage-timeout 1800 \
  --max-unmodified-solver-steps 6 --solver-tool-first \
  --structured-synthesis-prompt --detailed-training-feedback \
  --no-write-rescue-timeout 600 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
  --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 --precommit-output-limit 1 \
  --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 --airv-mode single \
  --single-code-only --code-only-phase2-prompt --job-order visible-sjf \
  --concurrency 4 --deadline-seconds 10800 --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" --task-panel dev --prompt-only-test-inputs \
  --stop-on-training-pass --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
if [[ -s "$root/records.json" && -s "$root/submission.json" ]]; then cp "$root/records.json" "$root/final.records.json"; fi
if [[ "$runner_rc" -eq 0 && -s "$root/final.records.json" ]]; then
  touch "$root/GENERATION_COMPLETE"
else
  printf 'runner_rc=%s\n' "$runner_rc" >"$root/FAILED"
fi
exit "$runner_rc"
