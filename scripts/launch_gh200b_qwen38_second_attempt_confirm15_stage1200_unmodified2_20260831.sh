#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-second-attempt-confirm15-stage1200-unmodified2-20260831
root=$repo/eval_out/qwen38_primary_preserving_second_attempt_confirm15_stage1200_unmodified2_c8_gh200b_20260831
status=$repo/eval_out/qwen38_second_attempt_confirm15_stage1200_unmodified2_20260831.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
baseline=$bundle/prepared/baseline_primary_submission.json
baseline_manifest=$bundle/prepared/baseline_primary_manifest.json
panel=$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_second_attempt_confirm15_stage1200_unmodified2_gh200b_plan_20260831.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_exit() {
  rc=$?
  if [[ -d "$root" ]]; then
    printf 'runner_status=%s\nfinished_at=%s\n' "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
    if [[ "$rc" -ne 0 ]]; then
      printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
    fi
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 2a986a514e0e759130fbf8539fd2c7768f36c77bb40c4530c3555db9646f567b ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == c7509b247d29c2f9b282e6fbfa29eb4319ba328034a7a75b129e9f5454d4650d ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == 5ba575db1fb877400e00ae4ee42ee4b71bc7b76a81e8fde9c31fe2b5175198a0 ]]
[[ "$(sha256sum "$baseline_manifest" | awk '{print $1}')" == 7df6adba81c3bcb581844a9f749769c76a5ecbe282740fcafb034ce097418ea9 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 149f801624688b8f9a2b827b80e7a4649932d6f15539ee626e30f8f9d0f72339 ]]

python3 - "$panel" "$plan" "$baseline" "$baseline_manifest" "$challenges" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel_path, plan_path, baseline_path, manifest_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
baseline = json.loads(baseline_path.read_text())
manifest = json.loads(manifest_path.read_text())
challenges = json.loads(challenges_path.read_text())
task_ids = [str(value) for value in panel.get("dev_task_ids") or []]
if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel SHA-256 mismatch")
if task_ids != manifest.get("task_ids") or len(task_ids) != 15:
    raise SystemExit("prepared and frozen task manifests differ")
if sum(len(challenges[t]["test"]) for t in task_ids) != 25:
    raise SystemExit("confirm15 query count mismatch")
if manifest.get("solution_file_read") is not False or panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("label-safety assertion failed")
if manifest.get("attempt_1_candidate_count") != 25 or manifest.get("attempt_2_placeholder_count") != 25:
    raise SystemExit("baseline candidate-count contract mismatch")
settings = plan.get("settings") or {}
if settings.get("max_unmodified_solver_steps") != 2:
    raise SystemExit("early-handoff setting mismatch")
if settings.get("stage_timeout_seconds") != 1200 or settings.get("deadline_seconds") != 4800:
    raise SystemExit("time-bound setting mismatch")
for task_id in task_ids:
    if len(baseline[task_id]) != len(challenges[task_id]["test"]):
        raise SystemExit(f"baseline query mismatch: {task_id}")
    for row in baseline[task_id]:
        if row.get("attempt_1") == [[0]] or row.get("attempt_2") != [[0]]:
            raise SystemExit(f"baseline slot policy mismatch: {task_id}")
PY

/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen35_arc_opsd_lora\.py' \
  '/scripts/run_qwen38_light_ttt_airv\.py' \
  '/scripts/run_qwen38_nested_loo_ttt_airv\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator or trainer is active: $pattern" >&2
    exit 17
  fi
done

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'
if curl -fsS --max-time 5 http://127.0.0.1:8000/metrics \
  | grep -Eq 'vllm:num_requests_(running|waiting)\{[^}]*\} [1-9]'; then
  say 'refusing launch because the model server is already serving requests' >&2
  exit 18
fi

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-primary-preserving-second-attempt-confirm15-stage1200-unmodified2-gh200b-v1\n'
  printf 'task_count=15\nquery_count=25\nconcurrency=8\npanel_name=confirm\n'
  printf 'stage_timeout_seconds=1200\nmax_unmodified_solver_steps=2\nmatched_control_max_unmodified_solver_steps=6\n'
  printf 'preserved_primary_candidates=25\nempty_attempt_2_candidates=25\n'
  printf 'solution_file_available_to_generation=false\nprompt_only_test_inputs=true\n'
  sha256sum "$baseline" "$baseline_manifest" "$panel" "$plan" "$runner" \
    "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py" \
    "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"

set +e
timeout --signal=TERM --kill-after=60 5400 \
  env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$baseline" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 1200 \
  --max-unmodified-solver-steps 2 \
  --detailed-training-feedback \
  --no-write-rescue-timeout 600 \
  --no-write-rescue-variant xhigh \
  --no-write-rescue-max-steps 8 \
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
  --structured-synthesis-prompt \
  --single-code-only \
  --code-only-phase2-prompt \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 4800 \
  --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" \
  --task-panel dev \
  --prompt-only-test-inputs \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
runner_status=${PIPESTATUS[0]}
set -e

if [[ -s "$root/records.json" ]]; then
  cp --reflink=auto "$root/records.json" "$root/final.records.json"
fi
if [[ "$runner_status" == 0 && -s "$root/final.records.json" && -s "$root/submission.json" ]]; then
  printf '%s\n' "$(date -Is)" >"$root/GENERATION_COMPLETE"
  trap - EXIT
  printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
  exit 0
fi
exit "$runner_status"
