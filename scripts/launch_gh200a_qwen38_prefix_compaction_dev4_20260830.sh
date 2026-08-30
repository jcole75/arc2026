#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-prefix-compaction-dev4-20260830
control_root=$repo/eval_out/qwen38_prefix_compaction_dev4_control_c4_gh200a_20260830
candidate_root=$repo/eval_out/qwen38_prefix_compaction_dev4_candidate_c4_gh200a_20260830
status=$repo/eval_out/qwen38_prefix_compaction_dev4_20260830.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
empty=$bundle/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
panel=$bundle/docs/experiments/qwen38_prefix_compaction_dev4_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_prefix_compaction_dev4_plan_20260830.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_exit() {
  rc=$?
  printf 'runner_status=%s\nfinished_at=%s\n' "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  if [[ "$rc" -ne 0 ]]; then
    for root in "$control_root" "$candidate_root"; do
      if [[ -d "$root" && ! -e "$root/GENERATION_COMPLETE" ]]; then
        printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
      fi
    done
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$control_root" && ! -e "$candidate_root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 4e7131efaf73bc28d93108548e4622f58af45ff6dc90d62f02934e0cf1e1ab50 ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == b94d87e533309aa7e10da8364984cedbfb6c6c54818e4581cc0593a37e8b0985 ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 7a32ef11c888434226b6d64aebc683ca0d1bdbb9183745313c5dd9a0ff07a718 ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == a5f24041b81418093bea6476619a05ad319e19bb5cc0c7264a30c273e2006894 ]]
[[ "$(sha256sum "$bundle/src/modules/opencode_arc_runner.py" | awk '{print $1}')" == e09f137d50507b35c05b899f1cf39bb17648576de787a4f945add2c276ffc386 ]]

python3 - "$panel" "$plan" "$challenges" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel_path, plan_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
task_ids = [str(value) for value in panel["dev_task_ids"]]
if task_ids != ["332f06d7", "446ef5d2", "581f7754", "dd6b8c4b"]:
    raise SystemExit("dev4 task manifest drift")
if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel SHA-256 mismatch")
if len(task_ids) != 4 or sum(len(challenges[task]["test"]) for task in task_ids) != 7:
    raise SystemExit("dev4 panel count mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("label-safety assertion failed")
if panel.get("selection_used_generation_runtime") is not True:
    raise SystemExit("systems-panel selection provenance missing")
arms = plan.get("arms") or []
expected = [
    ("matched_relay_control", 1_000_000_000, 500_000_000, False),
    ("prefix_recent_compaction", 131_072, 65_536, True),
]
observed = [
    (
        arm.get("name"),
        arm.get("context_compaction_threshold_chars"),
        arm.get("context_compaction_tail_chars"),
        arm.get("expected_intervention"),
    )
    for arm in arms
]
if observed != expected:
    raise SystemExit("paired compaction arm contract drift")
PY

/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen35_arc_opsd_lora\.py' \
  '/scripts/run_qwen38_light_ttt_airv\.py' \
  '/scripts/evaluate_candidate_input_verifier\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator or trainer is active: $pattern" >&2
    exit 17
  fi
done

check_server() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
    | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'
}

run_arm() {
  arm=$1
  root=$2
  threshold=$3
  tail=$4
  check_server
  [[ ! -e "$root" ]]
  mkdir -p "$root"
  printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
  {
    printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
    printf 'protocol=qwen38-prefix-compaction-dev4-paired-v1\narm=%s\n' "$arm"
    printf 'task_count=4\nquery_count=7\nconcurrency=4\npanel_name=dev\n'
    printf 'stage_timeout_seconds=1800\nprecommit_timeout_seconds=1\n'
    printf 'context_compaction_threshold_chars=%s\ncontext_compaction_tail_chars=%s\n' "$threshold" "$tail"
    printf 'solution_file_available_to_generation=false\nstandard_solver_prompt=true\n'
    printf 'single_code_only=false\nsolver_tool_first=false\nprompt_only_test_inputs=true\n'
    printf 'sandbox_network_mode=isolated\ncharacter_budgets_are_not_model_tokens=true\n'
    sha256sum "$empty" "$panel" "$plan" "$runner" \
      "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
      "$bundle/src/modules/nvarc_opencode_ensemble.py" \
      "$bundle/src/modules/opencode_arc_runner.py" \
      "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
  } >"$root/PROVENANCE_START.txt"

  set +e
  timeout --signal=TERM --kill-after=60 2400 \
    env PYTHONPATH="$bundle" python3 -u "$runner" \
    --challenges "$challenges" \
    --nvarc-submission "$empty" \
    --output "$root/submission.json" \
    --records-output "$root/records.json" \
    --scratch-root "$root/scratch" \
    --base-url http://127.0.0.1:8000 \
    --model-id qwen38-nvfp4 \
    --opencode-variant xhigh \
    --context-size 65536 \
    --output-limit 32768 \
    --stage-timeout 1800 \
    --precommit-timeout 1 \
    --recovery-timeout 1 \
    --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 \
    --reconcile-timeout 900 \
    --precommit-reasoning-budget 0 \
    --no-precommit-format-repair \
    --precommit-output-limit 1 \
    --direct-output-limit 8192 \
    --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 \
    --airv-mode single \
    --job-order visible-sjf \
    --concurrency 4 \
    --deadline-seconds 2100 \
    --final-buffer-seconds 60 \
    --task-panel-manifest "$panel" \
    --task-panel dev \
    --prompt-only-test-inputs \
    --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox \
    --sandbox-network-mode isolated \
    --context-compaction-threshold-chars "$threshold" \
    --context-compaction-tail-chars "$tail" \
    2>&1 | tee "$root/run.log"
  runner_status=${PIPESTATUS[0]}
  set -e

  if [[ -s "$root/records.json" ]]; then
    cp --reflink=auto "$root/records.json" "$root/final.records.json"
  fi
  if [[ "$runner_status" == 0 && -s "$root/final.records.json" && -s "$root/submission.json" ]]; then
    printf '%s\n' "$(date -Is)" >"$root/GENERATION_COMPLETE"
    return 0
  fi
  printf '%s rc=%s\n' "$(date -Is)" "$runner_status" >"$root/FAILED"
  return "$runner_status"
}

say 'starting matched relay control'
run_arm matched_relay_control "$control_root" 1000000000 500000000
check_server
say 'matched relay control complete; starting compaction candidate'
run_arm prefix_recent_compaction "$candidate_root" 131072 65536
check_server

trap - EXIT
printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
say 'both prefix-compaction dev4 generation arms complete'
