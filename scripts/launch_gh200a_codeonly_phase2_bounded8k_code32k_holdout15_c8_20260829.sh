#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
root=$repo/eval_out/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_holdout15_c8_gh200a_20260829
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
protocol=$repo/scripts/eval_opencode_precommit_reconcile_arc2.py
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 4ce16b8a07f39b9ba57a7288f71543bcdaa460f395f517122e2ca2dcbf7afd1b ]]
[[ "$(sha256sum "$protocol" | awk '{print $1}')" == ae3f20e23f4b132aa19e1ab1a183438d2b73f26d9afb5075b3b1fe22e4e4e932 ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' | grep -v "$0" | grep -v 'pgrep -af' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 1
fi

mkdir -p "$root"
cat >"$root/PROVENANCE_START.txt" <<EOF
generated_at=$(date -Is)
host=$(hostname)
purpose=matched holdout15 test of exact Phase-2 code prompt with the non-additive precommit stage removed
tasks=$tasks
context_size=65536
reasoning_budget=8192
output_limit=32768
single_code_only=true
code_only_phase2_prompt=true
concurrency=8
job_order=visible-sjf
deadline_seconds=10800
sandbox_network_mode=isolated
EOF
sha256sum "$challenges" "$nvarc" "$runner" "$protocol" >>"$root/PROVENANCE_START.txt"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

exec python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$nvarc" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 3600 \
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
  --deadline-seconds 10800 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
