#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-precommit-only-ab8-c4x2-20260831
control_root=$repo/eval_out/qwen38_precommit_ab8_full_control_c4_gh200b_20260831
candidate_root=$repo/eval_out/qwen38_precommit_ab8_none_candidate_c4_gh200b_20260831
status=$repo/eval_out/qwen38_precommit_ab8_c4x2_gh200b_20260831.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
empty=$bundle/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
panel=$bundle/docs/experiments/qwen38_precommit_ab8_panel_20260831.json
plan=$bundle/docs/experiments/qwen38_precommit_only_ab8_c4x2_gh200b_plan_20260831.json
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
[[ "$(sha256sum "$empty" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]

python3 - "$panel" "$plan" "$challenges" <<'PY'
import json
from pathlib import Path
import sys

panel_path, plan_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
expected = [
    "16de56c4", "221dfab4", "3dc255db", "53fb4810",
    "7666fa5d", "78332cb0", "d35bdbdc", "f560132c",
]
if panel.get("dev_task_ids") != expected:
    raise SystemExit("AB8 task manifest drift")
if len(expected) != 8 or sum(len(challenges[task]["test"]) for task in expected) != 14:
    raise SystemExit("AB8 panel count drift")
if panel.get("generation_receives_solution_labels") is not False:
    raise SystemExit("generation label-safety assertion failed")
shared = plan["shared"]
required = {
    "stage_timeout_seconds": 14400,
    "context_size": 65536,
    "output_limit": 32768,
    "concurrency_per_arm": 4,
    "aggregate_concurrency": 8,
    "solver_use_precommit_reasoning": False,
    "solution_file_available_to_generation": False,
}
for key, value in required.items():
    if shared.get(key) != value:
        raise SystemExit(f"shared plan invariant failed: {key}")
arms = plan["arms"]
observed = [
    (arm["name"], arm["precommit_timeout_seconds"],
     arm["precommit_reasoning_budget"], arm["precommit_output_limit"])
    for arm in arms
]
if observed != [
    ("full_precommit_control", 14400, 8192, 32768),
    ("no_precommit_candidate", 1, 0, 1),
]:
    raise SystemExit("paired arm contract drift")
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
  precommit_timeout=$3
  precommit_budget=$4
  precommit_limit=$5
  unrestricted=$6
  check_server
  [[ ! -e "$root" ]]
  mkdir -p "$root"
  printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
  {
    printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
    printf 'protocol=qwen38-precommit-only-intervention-ab8-c4x2-gh200b-v1\narm=%s\n' "$arm"
    printf 'task_count=8\nquery_count=14\nconcurrency=4\npanel_name=dev\n'
    printf 'stage_timeout_seconds=14400\nprecommit_timeout_seconds=%s\n' "$precommit_timeout"
    printf 'precommit_reasoning_budget=%s\nprecommit_output_limit=%s\n' "$precommit_budget" "$precommit_limit"
    printf 'solution_file_available_to_generation=false\nprompt_only_test_inputs=true\n'
    printf 'sandbox_network_mode=isolated\nsolver_use_precommit_reasoning=false\n'
    sha256sum "$empty" "$panel" "$plan" "$runner" \
      "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
      "$bundle/src/modules/nvarc_opencode_ensemble.py" \
      "$bundle/src/modules/opencode_arc_runner.py" \
      "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
  } >"$root/PROVENANCE_START.txt"

  extra=()
  if [[ "$unrestricted" == true ]]; then
    extra+=(--precommit-unrestricted-reasoning)
  fi
  set +e
  timeout --signal=TERM --kill-after=60 7800 \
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
    --stage-timeout 14400 \
    --precommit-timeout "$precommit_timeout" \
    --recovery-timeout 1 \
    --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 \
    --reconcile-timeout 900 \
    --precommit-reasoning-budget "$precommit_budget" \
    --no-precommit-format-repair \
    --precommit-output-limit "$precommit_limit" \
    "${extra[@]}" \
    --direct-output-limit 8192 \
    --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 \
    --airv-mode single \
    --job-order visible-sjf \
    --concurrency 4 \
    --deadline-seconds 7200 \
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
    return 0
  fi
  printf '%s rc=%s\n' "$(date -Is)" "$runner_status" >"$root/FAILED"
  return "$runner_status"
}

say 'starting matched precommit control and no-precommit candidate at c4+c4'
run_arm full_precommit_control "$control_root" 14400 8192 32768 true &
control_pid=$!
run_arm no_precommit_candidate "$candidate_root" 1 0 1 false &
candidate_pid=$!
control_rc=0
candidate_rc=0
wait "$control_pid" || control_rc=$?
wait "$candidate_pid" || candidate_rc=$?
check_server
if [[ "$control_rc" -ne 0 || "$candidate_rc" -ne 0 ]]; then
  say "paired arm failure: control=$control_rc candidate=$candidate_rc" >&2
  exit 19
fi

trap - EXIT
printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
say 'both precommit A/B generation arms complete'
