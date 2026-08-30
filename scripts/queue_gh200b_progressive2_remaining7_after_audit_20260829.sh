#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
gate=$repo/eval_out/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c8_first8_gh200b_retry_20260829/PROMOTE_REMAINING7
run=$repo/eval_out/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c7_remaining7_gh200b_20260829
records=$run/progressive2_pre32k_xhigh_c7_remaining7.records.json
final_records=$run/progressive2_pre32k_xhigh_c7_remaining7.final.records.json
submission=$run/progressive2_pre32k_xhigh_c7_remaining7.submission.json
pid_file=$run/evaluator.pid
tasks=7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
say "waiting for the independently audited first8 promotion marker"
while [[ ! -s "$gate" ]]; do sleep 15; done
[[ "$(cat "$gate")" == PROMOTE_PROGRESSIVE2_REMAINING7_20260829 ]]
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78 ]]
[[ "$(sha256sum scripts/eval_opencode_precommit_reconcile_arc2.py | awk '{print $1}')" == 0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c ]]
[[ "$(sha256sum src/modules/opencode_arc_runner.py | awk '{print $1}')" == 7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e ]]
[[ "$(sha256sum dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ ! -e "$run" ]]

if pgrep -af 'orchestrate_opencode_experiment_queue.py|run_nvarc_opencode_fallback.py' \
    | grep -v "$run" | grep -v 'pgrep -af' | grep -q .; then
  say "another OpenCode evaluator remains active; refusing overlap" >&2
  exit 1
fi
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

install -d -o ubuntu -g ubuntu "$run"
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "protocol=progressive2_identity_then_rot90"
  echo "task_selection=frozen_remaining7_after_first8"
  echo "task_ids=$tasks"
  echo "concurrency=7"
  echo "context_size=65536"
  echo "output_limit=32768"
  echo "deadline_seconds=7200"
  echo "query_labels_used_for_routing=false"
  sha256sum scripts/run_nvarc_opencode_fallback.py \
    scripts/eval_opencode_precommit_reconcile_arc2.py \
    src/modules/opencode_arc_runner.py \
    dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
    eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
} >"$run/PROVENANCE_START.txt"

say "launching strict remaining7 progressive2 c7 continuation"
runuser -u ubuntu -- /usr/bin/python3 -u scripts/run_nvarc_opencode_fallback.py \
  --challenges dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --nvarc-submission eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json \
  --output "$submission" \
  --records-output "$records" \
  --scratch-root "$run/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 3600 \
  --precommit-timeout 3600 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 8192 \
  --precommit-unrestricted-reasoning \
  --no-precommit-format-repair \
  --precommit-output-limit 32768 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --airv-mode progressive2 \
  --job-order visible-sjf \
  --progressive-multiplex-endpoints \
  --concurrency 7 \
  --deadline-seconds 7200 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  >"$run/run.log" 2>&1 &
evaluator_pid=$!
dashboard_pid=""
for _ in $(seq 1 50); do
  dashboard_pid=$(pgrep -P "$evaluator_pid" -f 'run_nvarc_opencode_fallback.py' | head -n 1 || true)
  [[ -n "$dashboard_pid" ]] && break
  sleep 0.1
done
printf '%s\n' "${dashboard_pid:-$evaluator_pid}" >"$pid_file"
set +e
wait "$evaluator_pid"
status=$?
set -e
[[ ! -s "$records" ]] || cp "$records" "$final_records"
if [[ $status -ne 0 ]]; then
  printf '%s exit_status=%s\n' "$(date -Is)" "$status" >"$run/FAILED"
  exit "$status"
fi
[[ -s "$final_records" && -s "$submission" ]]
printf '%s\n' "$(date -Is)" >"$run/QUEUE_COMPLETE"
say "progressive2 remaining7 continuation complete"
