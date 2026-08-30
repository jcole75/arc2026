#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-wikiskill-public-validation8-20260830
control_root=$repo/eval_out/qwen38_wikiskill_public_validation8_control_c4_gh200b_20260830
treatment_root=$repo/eval_out/qwen38_wikiskill_public_validation8_treatment_c4_gh200b_20260830
status=$repo/eval_out/qwen38_wikiskill_public_validation8_ab_20260830.status
challenges=$bundle/data/arc-agi-2_training_challenges.json
empty=$bundle/eval_out/arc2_training1000_empty_submission_20260830.json
panel=$bundle/docs/experiments/qwen38_wikiskill_public_validation8_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_wikiskill_public_validation8_ab_plan_20260830.json
skill=$bundle/eval_out/arc2_wikiskill_public_process_v1_20260830/skill_addendum.md
runner=$bundle/scripts/run_nvarc_opencode_fallback.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_exit() {
  rc=$?
  printf 'runner_status=%s\nfinished_at=%s\n' "$rc" "$(date -Is)" >"$status" 2>/dev/null || true
  if [[ "$rc" -ne 0 ]]; then
    for root in "$control_root" "$treatment_root"; do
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
[[ ! -e "$control_root" && ! -e "$treatment_root" ]]
[[ -s "$bundle/.BUNDLE_SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet .BUNDLE_SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5 ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == 42664007348d5402515266ac87bb605206568e4258b8eaf054a609536230c0e2 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 71cd4b4e79f5308e2c8c2ccd98a1b770a08ad8b14f5ed151893d4a21129ba75a ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 2d254fa8871b80c78663ce84364f03fdf2c527c1ef050646433a693bbb93df9e ]]
[[ "$(sha256sum "$skill" | awk '{print $1}')" == 9dab91cc65ee4bf730fbecd1a4d3582131fe527b00a79a870e570c1f38336990 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 134f1960560aa7936c35a361e0f1d792f19016bd7fbd73023b19c8aac1d75914 ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == fb6680277dedc3fd890a51d79324a778c39887e3ee0712738416b5f98ec1445a ]]

python3 - "$panel" "$plan" "$challenges" "$skill" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel_path, plan_path, challenges_path, skill_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
task_ids = [str(value) for value in panel["dev_task_ids"]]
expected = [
    "00576224", "007bbfb7", "009d5c81", "00d62c1b",
    "00dbd492", "017c7c7b", "025d127b", "03560426",
]
if task_ids != expected:
    raise SystemExit("public validation task manifest drift")
if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel SHA-256 mismatch")
if len(task_ids) != 8 or sum(len(challenges[task]["test"]) for task in task_ids) != 8:
    raise SystemExit("public validation8 count mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("label-safety assertion failed")
if plan["arms"]["treatment"]["wikiskill_process_addendum_sha256"] != hashlib.sha256(skill_path.read_bytes()).hexdigest():
    raise SystemExit("treatment skill SHA-256 mismatch")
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
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'

run_arm() {
  arm=$1
  root=$2
  addendum=$3
  mkdir -p "$root"
  printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
  {
    printf 'generated_at=%s\nhost=%s\narm=%s\n' "$(date -Is)" "$(hostname)" "$arm"
    printf 'protocol=qwen38-wikiskill-public-validation8-ab-v1\n'
    printf 'task_count=8\nquery_count=8\nconcurrency=4\npanel_name=dev\n'
    printf 'source_is_public_training=true\nsolution_file_available_to_generation=false\n'
    printf 'stage_timeout_seconds=1800\nmax_unmodified_solver_steps=6\n'
    printf 'structured_synthesis_prompt=true\nprompt_only_test_inputs=true\n'
    printf 'sandbox_network_mode=isolated\n'
    if [[ -n "$addendum" ]]; then
      printf 'wikiskill_process_addendum_sha256=9dab91cc65ee4bf730fbecd1a4d3582131fe527b00a79a870e570c1f38336990\n'
    else
      printf 'wikiskill_process_addendum_sha256=none\n'
    fi
    sha256sum "$empty" "$panel" "$plan" "$runner" "$challenges" \
      "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
      "$bundle/src/modules/nvarc_opencode_ensemble.py" \
      "$bundle/src/modules/opencode_arc_runner.py" \
      "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
    [[ -z "$addendum" ]] || sha256sum "$addendum"
  } >"$root/PROVENANCE_START.txt"

  command=(
    timeout --signal=TERM --kill-after=60 5400
    env PYTHONPATH="$bundle" python3 -u "$runner"
    --challenges "$challenges"
    --nvarc-submission "$empty"
    --output "$root/submission.json"
    --records-output "$root/records.json"
    --scratch-root "$root/scratch"
    --base-url http://127.0.0.1:8000
    --model-id qwen38-nvfp4
    --opencode-variant xhigh
    --context-size 65536
    --output-limit 32768
    --stage-timeout 1800
    --max-unmodified-solver-steps 6
    --precommit-timeout 1
    --recovery-timeout 1
    --final-candidate-timeout 1
    --reconcile-timeout 1
    --precommit-reasoning-budget 0
    --no-precommit-format-repair
    --precommit-output-limit 1
    --direct-output-limit 8192
    --direct-candidate-output-limit 12288
    --final-candidate-reasoning-budget 2048
    --single-code-only
    --code-only-phase2-prompt
    --arc2-agent-skill
    --detailed-training-feedback
    --no-write-rescue-timeout 600
    --no-write-rescue-variant xhigh
    --no-write-rescue-max-steps 8
    --airv-mode single
    --job-order visible-sjf
    --concurrency 4
    --deadline-seconds 4800
    --final-buffer-seconds 60
    --task-panel-manifest "$panel"
    --task-panel dev
    --prompt-only-test-inputs
    --opencode-bin /home/ubuntu/.opencode/bin/opencode
    --bwrap-bin /usr/bin/bwrap
    --opencode-sandbox
    --sandbox-network-mode isolated
  )
  [[ -z "$addendum" ]] || command+=(--wikiskill-process-addendum-file "$addendum")

  set +e
  "${command[@]}" 2>&1 | tee "$root/run.log"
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

say 'starting simultaneous c4 control and public-trace WikiSkill treatment'
run_arm control "$control_root" "" &
control_pid=$!
run_arm treatment "$treatment_root" "$skill" &
treatment_pid=$!
set +e
wait "$control_pid"
control_rc=$?
wait "$treatment_pid"
treatment_rc=$?
set -e
if [[ "$control_rc" -ne 0 || "$treatment_rc" -ne 0 ]]; then
  say "paired generation failure control=$control_rc treatment=$treatment_rc" >&2
  exit 23
fi

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
trap - EXIT
printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
say 'both public WikiSkill validation8 generation arms complete'
