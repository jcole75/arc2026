#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-compact-code-teacher-public64-retry2-20260831
root=$repo/eval_out/qwen38_compact_code_teacher_public64_c8_gh200b_retry2_20260831
challenges=$bundle/data/arc-agi-2_training_challenges.json
empty=$bundle/eval_out/arc2_training1000_empty_submission_20260830.json
panel=$bundle/docs/experiments/qwen38_compact_code_teacher_public64_runner_panel_retry2_20260831.json
plan=$bundle/docs/experiments/qwen38_compact_code_teacher_public64_plan_retry2_20260831.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_exit() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" && ! -e "$root/GENERATION_COMPLETE" ]]; then
    printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" && -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5 ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == 42664007348d5402515266ac87bb605206568e4258b8eaf054a609536230c0e2 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == f219d9d66e71add85cf558d4699fdf714cf547782bf120f0204c96fc458324b6 ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 044909125c29007c53c4aa292d919fe8253f2ba5673155104d94f149043a8853 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 134f1960560aa7936c35a361e0f1d792f19016bd7fbd73023b19c8aac1d75914 ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == fb6680277dedc3fd890a51d79324a778c39887e3ee0712738416b5f98ec1445a ]]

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
if task_ids != panel["task_ids"] or len(task_ids) != 64 or len(set(task_ids)) != 64:
    raise SystemExit("public64 task manifest drift")
if sum(len(challenges[task_id]["test"]) for task_id in task_ids) != 64:
    raise SystemExit("public64 query count drift")
if panel["selection"]["used_solution_labels"] is not False:
    raise SystemExit("panel selection label-safety drift")
if plan["panel"]["manifest_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan/panel hash mismatch")
if plan["generation"]["deadline_seconds"] != 7200 or plan["model"]["concurrency"] != 8:
    raise SystemExit("public64 generation schedule drift")
if not plan["protocol_guards"]["solutions_in_generation_bundle"] is False:
    raise SystemExit("solutions bundle contract drift")
for task_id in task_ids:
    task = challenges[task_id]
    if not task.get("train") or not task.get("test"):
        raise SystemExit(f"malformed public training task: {task_id}")
    if any(set(row) != {"input"} for row in task["test"]):
        raise SystemExit(f"test label present in challenge: {task_id}")
PY

if find "$bundle" -type f \( -iname '*solutions*.json' -o -iname '*solution*.json' \) -print -quit | grep -q .; then
  say 'solution file found in generation bundle' >&2
  exit 15
fi
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada' \
  '/scripts/run_codet5'; do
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
  printf 'protocol=qwen38-compact-code-teacher-public64-v1\n'
  printf 'task_count=64\nquery_count=64\nconcurrency=8\npanel_name=dev\n'
  printf 'source_is_public_training=true\nsolution_file_available_to_generation=false\n'
  printf 'stage_timeout_seconds=1800\nmax_unmodified_solver_steps=6\n'
  printf 'structured_synthesis_prompt=true\nprompt_only_test_inputs=true\n'
  printf 'sandbox_network_mode=isolated\n'
  sha256sum "$empty" "$panel" "$plan" "$runner" "$challenges" \
    "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py" \
    "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"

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
  --stage-timeout 1800 \
  --max-unmodified-solver-steps 6 \
  --precommit-timeout 1 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-timeout 1 \
  --precommit-reasoning-budget 0 \
  --no-precommit-format-repair \
  --precommit-output-limit 1 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --single-code-only \
  --code-only-phase2-prompt \
  --arc2-agent-skill \
  --detailed-training-feedback \
  --no-write-rescue-timeout 600 \
  --no-write-rescue-variant xhigh \
  --no-write-rescue-max-steps 8 \
  --airv-mode single \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 7200 \
  --final-buffer-seconds 90 \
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
if [[ "$runner_status" -ne 0 || ! -s "$root/final.records.json" || ! -s "$root/submission.json" ]]; then
  printf '%s rc=%s\n' "$(date -Is)" "$runner_status" >"$root/FAILED"
  exit "$runner_status"
fi
python3 - "$root/final.records.json" "$panel" <<'PY'
import json
from pathlib import Path
import sys

records = json.loads(Path(sys.argv[1]).read_text())["records"]
panel = json.loads(Path(sys.argv[2]).read_text())
attempted = {str(row["task_id"]) for row in records}
expected = set(panel["dev_task_ids"])
if not attempted <= expected or len(attempted) == 0:
    raise SystemExit("records contain out-of-panel or zero tasks")
print(json.dumps({"attempted_tasks": len(attempted), "expected_tasks": len(expected)}))
PY
date -Is >"$root/GENERATION_COMPLETE"
trap - EXIT
say 'public64 compact-code teacher generation complete'
