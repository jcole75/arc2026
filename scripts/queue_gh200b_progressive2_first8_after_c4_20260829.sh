#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor_root=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre32k_xhigh_c4_holdout15_gh200b_20260829
predecessor_state=$predecessor_root/orchestrator.state.json
run=$repo/eval_out/qwen38_27b_nvfp4_progressive2_pre32k_xhigh_c8_first8_gh200b_retry_20260829
records=$run/progressive2_pre32k_xhigh_c8_first8.records.json
final_records=$run/progressive2_pre32k_xhigh_c8_first8.final.records.json
submission=$run/progressive2_pre32k_xhigh_c8_first8.submission.json
pid_file=$run/evaluator.pid
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ "$(sha256sum scripts/run_nvarc_opencode_fallback.py | awk '{print $1}')" == a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78 ]]
[[ "$(sha256sum scripts/eval_opencode_precommit_reconcile_arc2.py | awk '{print $1}')" == 0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c ]]
[[ "$(sha256sum src/modules/opencode_arc_runner.py | awk '{print $1}')" == 7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e ]]
[[ "$(sha256sum dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ ! -e "$run" ]]

say "waiting for matched c4/pre32K predecessor to finish naturally"
while ! python3 - "$predecessor_state" <<'PY'
import json, sys
try:
    state = json.load(open(sys.argv[1]))
except (FileNotFoundError, json.JSONDecodeError):
    raise SystemExit(1)
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
raise SystemExit(0 if len(statuses) == 15 and all(value == "complete" for value in statuses) else 1)
PY
do
  sleep 30
done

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
  echo "task_selection=frozen_first8_manifest_order"
  echo "task_ids=$tasks"
  echo "concurrency=8"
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

say "launching strict first8 progressive2 c8 screen"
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
  --concurrency 8 \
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
if [[ -s "$records" ]]; then
  cp "$records" "$final_records"
fi
if [[ $status -ne 0 ]]; then
  printf '%s exit_status=%s\n' "$(date -Is)" "$status" >"$run/FAILED"
  exit "$status"
fi
[[ -s "$final_records" && -s "$submission" ]]
printf '%s\n' "$(date -Is)" >"$run/QUEUE_COMPLETE"
say "progressive2 first8 screen complete"
