#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/qwen38-q4-l4emul-32k-c8-confirm15-20260830
repo=/home/ubuntu/arc2026
root=$repo/eval_out/qwen38_q4_l4emul_32k_c8_confirm15_gh200b_20260830
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
protocol=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
panel=$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_q4_l4emul_32k_c8_confirm15_gh200b_plan_20260830.json
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c SHA256SUMS >/dev/null)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 2a986a514e0e759130fbf8539fd2c7768f36c77bb40c4530c3555db9646f567b ]]
curl -fsS --max-time 5 http://127.0.0.1:8001/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8001/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-q4-l4emul-32k-c8 ]]
python3 - <<'PY'
import json, urllib.request
p=json.load(urllib.request.urlopen('http://127.0.0.1:8001/props', timeout=5))
slots=int(p.get('total_slots') or p.get('n_parallel') or 0)
ctx=int(p.get('n_ctx') or p.get('default_generation_settings',{}).get('n_ctx') or 0)
if slots != 8 or ctx != 32768:
    raise SystemExit(f'bad server topology total_slots={slots} n_ctx={ctx}')
PY
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' \
  | grep -v 'pgrep -af' | grep -v -F "$0" | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 1
fi

mkdir -p "$root"
cp "$plan" "$root/plan.json"
cp "$bundle/dashboard_settings.json" "$root/dashboard_settings.json"
curl -fsS http://127.0.0.1:8001/props >"$root/server_props_start.json"
{
  printf 'generated_at=%s\n' "$(date -Is)"
  printf 'host=%s\n' "$(hostname)"
  printf 'protocol=qwen38-q4-l4emul-32k-c8-confirm15-gh200b-v1\n'
  printf 'tasks=%s\n' "$tasks"
  printf 'request_context_size=32768\noutput_limit=28672\nstage_timeout_seconds=1800\n'
  printf 'server_total_context=262144\nserver_parallel=8\ncontext_per_slot=32768\n'
  printf 'concurrency=8\njob_order=visible-sjf\ndeadline_seconds=4800\n'
  printf 'single_code_only=true\ncode_only_phase2_prompt=true\nstop_on_training_pass=true\n'
  printf 'prompt_only_test_inputs=true\nsandbox_network_mode=isolated\n'
  sha256sum "$challenges" "$nvarc" "$runner" "$protocol" "$panel" "$plan"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

set +e
timeout --signal=TERM --kill-after=60 5400 env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$nvarc" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8001 \
  --model-id qwen38-q4-l4emul-32k-c8 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 32768 \
  --output-limit 28672 \
  --stage-timeout 1800 \
  --precommit-timeout 1 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 \
  --precommit-output-limit 1 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --airv-mode single \
  --single-code-only \
  --code-only-phase2-prompt \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 4800 \
  --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" \
  --task-panel dev \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
if [[ -s "$root/records.json" && -s "$root/submission.json" ]]; then
  cp "$root/records.json" "$root/final.records.json"
fi
if [[ "$runner_rc" -eq 0 && -s "$root/final.records.json" ]]; then
  touch "$root/GENERATION_COMPLETE"
else
  printf 'runner_rc=%s\n' "$runner_rc" >"$root/FAILED"
fi
exit "$runner_rc"
