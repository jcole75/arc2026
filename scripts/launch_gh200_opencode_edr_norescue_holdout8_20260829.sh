#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  printf 'usage: %s HOST_LABEL OUTPUT_LIMIT STAGE_TIMEOUT ROOT_SLUG\n' "$0" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
host_label=$1
output_limit=$2
stage_timeout=$3
root_slug=$4
[[ "$host_label" =~ ^gh200[ab]$ ]] || usage
[[ "$output_limit" == 32768 ]] || usage
[[ "$stage_timeout" == 1800 ]] || usage
[[ "$root_slug" =~ ^[a-zA-Z0-9_-]+$ ]] || usage

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-edr8-20260829
root=$repo/eval_out/$root_slug
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
protocol=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
harness=$bundle/src/modules/opencode_arc_runner.py
plan=$repo/docs/experiments/qwen38_opencode_edr_norescue_holdout8_plan_20260829.json
tasks=2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14

challenges_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
nvarc_sha=50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e
runner_sha=b9d0a1f0c9bb63741da4f41710cd742f5d600ffb3fe0fb22762c8c2efc000cc4
protocol_sha=afea89444b27bee7ff851cba70370092819965356a54a209d0c6219da24f4012
harness_sha=1ab611bed192ba543405f4895e1694ee342359b03be1ef5554477bdfafdcf35f

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$challenges_sha" ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == "$nvarc_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$runner_sha" ]]
[[ "$(sha256sum "$protocol" | awk '{print $1}')" == "$protocol_sha" ]]
[[ "$(sha256sum "$harness" | awk '{print $1}')" == "$harness_sha" ]]
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["protocol"]["structured_synthesis_prompt"])' "$plan")" == True ]]
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["protocol"]["no_write_rescue_timeout_seconds"])' "$plan")" == 0 ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py|eval_qwen38_opsd_merged_adapter_dev8.py' \
  | grep -v 'pgrep -af' | grep -q .; then
  printf 'another evaluator or trainer is active\n' >&2
  exit 1
fi

mkdir -p "$root"
{
  printf 'generated_at=%s\n' "$(date -Is)"
  printf 'host=%s\n' "$(hostname)"
  printf 'host_label=%s\n' "$host_label"
  printf 'purpose=one-factor EDR rescue-off matched8 ablation\n'
  printf 'tasks=%s\n' "$tasks"
  printf 'context_size=65536\noutput_limit=%s\nstage_timeout=%s\n' "$output_limit" "$stage_timeout"
  printf 'structured_synthesis_prompt=true\ndetailed_training_feedback=true\n'
  printf 'max_unmodified_solver_steps=10\nno_write_rescue_timeout=0\n'
  printf 'single_code_only=true\ncode_only_phase2_prompt=true\nconcurrency=8\n'
  printf 'job_order=visible-sjf\ndeadline_seconds=2400\nsandbox_network_mode=isolated\n'
  printf 'bundle=%s\n' "$bundle"
  sha256sum "$challenges" "$nvarc" "$runner" "$protocol" "$harness" "$plan"
} >"$root/PROVENANCE_START.txt"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

exec env PYTHONPATH="$bundle" python3 -u "$runner" \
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
  --output-limit "$output_limit" \
  --stage-timeout "$stage_timeout" \
  --max-unmodified-solver-steps 10 \
  --structured-synthesis-prompt \
  --detailed-training-feedback \
  --no-write-rescue-timeout 0 \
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
  --deadline-seconds 2400 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
