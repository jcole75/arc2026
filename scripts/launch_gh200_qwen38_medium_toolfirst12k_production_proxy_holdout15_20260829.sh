#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 HOST_LABEL OUTPUT_LIMIT STAGE_TIMEOUT ROOT_SLUG" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
host_label=$1
output_limit=$2
stage_timeout=$3
root_slug=$4
[[ "$host_label" =~ ^gh200[ab]$ ]] || usage
[[ "$output_limit" == 12288 ]] || usage
[[ "$stage_timeout" == 1800 ]] || usage
[[ "$root_slug" =~ ^[a-zA-Z0-9_-]+$ ]] || usage

repo=/home/ubuntu/arc2026
root=$repo/eval_out/$root_slug
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$repo/scripts/run_nvarc_opencode_fallback.py
protocol=$repo/scripts/eval_opencode_precommit_reconcile_arc2.py
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
kaggle_source_sha=f41280aec91118ecfb79f4704b072788f74d70056efde73ab3280bd520c9e621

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
if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' \
  | grep -v 'pgrep -af' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 1
fi

mkdir -p "$root"
printf '%s\n' \
  "generated_at=$(date -Is)" \
  "host=$(hostname)" \
  "host_label=$host_label" \
  'purpose=NVFP4 GH200 quality and solves-per-hour proxy for submitted FP8 L4 production policy' \
  "kaggle_source_sha256=$kaggle_source_sha" \
  "tasks=$tasks" \
  'context_size=32768' \
  'output_limit=12288' \
  'stage_timeout=1800' \
  'opencode_variant=medium' \
  'progressive_repair_opencode_variant=medium' \
  'solver_tool_first=true' \
  'single_code_only=true' \
  'code_only_phase2_prompt=true' \
  'concurrency=6' \
  'job_order=visible-sjf' \
  'deadline_seconds=7200' \
  'prompt_only_test_inputs=true' \
  'stop_on_training_pass=true' \
  'sandbox_network_mode=isolated' \
  >"$root/PROVENANCE_START.txt"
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
  --opencode-variant medium \
  --progressive-repair-opencode-variant medium \
  --context-size 32768 \
  --output-limit 12288 \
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
  --solver-tool-first \
  --job-order visible-sjf \
  --concurrency 6 \
  --deadline-seconds 7200 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
