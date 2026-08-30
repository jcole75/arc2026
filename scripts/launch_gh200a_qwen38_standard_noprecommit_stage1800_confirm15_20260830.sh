#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-standard-noprecommit-stage1800-confirm15-20260830
root=$repo/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
status=$repo/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_20260830.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
empty=$bundle/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
panel=$bundle/docs/experiments/arc2_holdout30_label_free_panels_v1.json
plan=$bundle/docs/experiments/qwen38_standard_noprecommit_stage1800_confirm15_gh200a_plan_20260830.json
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
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == cb699ad4c2e6236e8aa88c53bb23cb68baf70c6c5cf6956055849d0936a6bacd ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 149f801624688b8f9a2b827b80e7a4649932d6f15539ee626e30f8f9d0f72339 ]]

python3 - "$panel" "$plan" "$challenges" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel_path, plan_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
task_ids = [str(value) for value in panel["confirm_task_ids"]]
if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel SHA-256 mismatch")
if len(task_ids) != 15 or sum(len(challenges[task]["test"]) for task in task_ids) != 25:
    raise SystemExit("confirm15 panel count mismatch")
if plan["panel"].get("selection_used_solution_labels") is not False:
    raise SystemExit("label-safety assertion failed")
agent = plan["agent"]
expected = {
    "single_code_only": False,
    "solver_tool_first": False,
    "solver_use_precommit_reasoning": False,
    "stage_timeout_seconds": 1800,
    "precommit_timeout_seconds": 1,
    "precommit_reasoning_budget": 0,
    "precommit_output_limit": 1,
}
for key, value in expected.items():
    if agent.get(key) != value:
        raise SystemExit(f"plan invariant failed: {key}")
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

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-standard-noprecommit-stage1800-confirm15-gh200a-v1\n'
  printf 'task_count=15\nquery_count=25\nconcurrency=8\npanel_name=confirm\n'
  printf 'stage_timeout_seconds=1800\nprecommit_timeout_seconds=1\n'
  printf 'precommit_output_limit=1\nsolution_file_available_to_generation=false\n'
  printf 'standard_solver_prompt=true\nsingle_code_only=false\nsolver_tool_first=false\n'
  printf 'prompt_only_test_inputs=true\nsandbox_network_mode=isolated\n'
  sha256sum "$empty" "$panel" "$plan" "$runner" \
    "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py" \
    "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"

set +e
timeout --signal=TERM --kill-after=60 4200 \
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
  --concurrency 8 \
  --deadline-seconds 3900 \
  --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" \
  --task-panel confirm \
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
