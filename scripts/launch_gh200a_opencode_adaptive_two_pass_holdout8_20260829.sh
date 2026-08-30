#!/usr/bin/env bash
set -Eeuo pipefail

# This launcher is intentionally self-contained and immutable once staged.  It
# is called by the queue service only after the predecessor and every other
# evaluator have gone away.  It never restarts, reconfigures, or stops vLLM.
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-adaptive-two-pass-holdout8-20260829
root=$repo/eval_out/qwen38_27b_nvfp4_opencode_adaptive_two_pass_holdout8_c8_gh200a_20260829
plan=$bundle/docs/experiments/qwen38_opencode_adaptive_two_pass_holdout8_plan_20260829.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
tasks=2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14
run_lock=$repo/eval_out/.gh200a-opencode-adaptive-two-pass-run.lock

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

launch_failed() {
  rc=$?
  printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/QUEUE_FAILED" 2>/dev/null || true
  exit "$rc"
}

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 8>"$run_lock"
if ! flock -n 8; then
  say 'adaptive two-pass launch lock is held; refusing duplicate evaluator' >&2
  exit 11
fi

[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$plan" && -s "$runner" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]

python3 - "$plan" "$tasks" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
tasks = sys.argv[2].split(",")
protocol = plan["protocol"]
panel = plan["panel"]
assert protocol["mode"] == "adaptive_two_pass"
assert protocol["first_variant"] == "medium"
assert protocol["second_variant"] == "xhigh"
assert protocol["first_stage_timeout_seconds"] == 900
assert protocol["second_stage_timeout_seconds"] == 900
assert protocol["maximum_task_budget_seconds"] == 1800
assert protocol["prompt_only_test_inputs"] is True
assert protocol["sandbox_network_mode"] == "isolated"
assert protocol["empty_nvarc_only"] is True
assert panel["task_ids"] == tasks
assert panel["task_count"] == 8
assert panel["query_count"] == 14
PY

# Preserve a queued root for the dashboard and reject any partial prior run.
if [[ -e "$root" ]]; then
  leftovers=$(find "$root" -mindepth 1 -maxdepth 1 \
    ! -name QUEUED ! -name QUEUE_PROVENANCE.txt -print -quit)
  if [[ -n "$leftovers" ]]; then
    say "refusing duplicate/partial adaptive root: $root" >&2
    exit 12
  fi
else
  mkdir -p "$root"
fi
rm -f "$root/QUEUED"
trap launch_failed ERR

# This is a second independent guard in case someone calls the launcher
# directly instead of going through the queue unit.
if pgrep -af 'run_nvarc_opencode_fallback\.py|orchestrate_opencode_experiment_queue\.py|train_qwen35_arc_opsd_lora\.py|eval_qwen38_opsd_merged_adapter_dev8\.py' \
  | grep -v 'pgrep -af' | grep -q .; then
  say 'another evaluator/trainer is active; refusing duplicate adaptive run' >&2
  printf '%s rc=13\n' "$(date -Is)" >"$root/QUEUE_FAILED"
  exit 13
fi

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

{
  printf 'generated_at=%s\n' "$(date -Is)"
  printf 'host=%s\n' "$(hostname)"
  printf 'purpose=adaptive medium tool-first plus conditional xhigh code-only canary\n'
  printf 'tasks=%s\n' "$tasks"
  printf 'mode=adaptive_two_pass\nfirst_variant=medium\nsecond_variant=xhigh\n'
  printf 'first_stage_timeout_seconds=900\nsecond_stage_timeout_seconds=900\nmaximum_task_budget_seconds=1800\n'
  printf 'context_size=65536\noutput_limit=32768\nconcurrency=8\n'
  printf 'prompt_only_test_inputs=true\nsandbox_network_mode=isolated\nempty_nvarc_only=true\n'
  printf 'structured_synthesis_prompt=true\ndetailed_training_feedback=true\n'
  printf 'bundle=%s\nplan=%s\n' "$bundle" "$plan"
  printf 'plan_sha256=%s\n' "$(sha256sum "$plan" | awk '{print $1}')"
  sha256sum "$challenges" "$nvarc" "$runner" "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py" "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
cp "$plan" "$root/plan.json"
printf '%s\n' "$(date -Is) pid=$$" >"$root/LAUNCHED"
printf '%s\n' "$$" >"$root/evaluator.pid"

say 'starting adaptive two-pass evaluator'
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
  --adaptive-first-variant medium \
  --adaptive-second-variant xhigh \
  --adaptive-first-stage-timeout 900 \
  --adaptive-second-stage-timeout 900 \
  --adaptive-first-max-agent-steps 12 \
  --adaptive-second-max-agent-steps 0 \
  --adaptive-first-reasoning-budget 4096 \
  --adaptive-second-min-remaining-seconds 60 \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 1800 \
  --max-unmodified-solver-steps 10 \
  --structured-synthesis-prompt \
  --detailed-training-feedback \
  --no-write-rescue-timeout 0 \
  --precommit-timeout 1 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 4096 \
  --precommit-output-limit 1 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --airv-mode adaptive_two_pass \
  --solver-tool-first \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 1860 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  >>"$root/run.log" 2>&1
