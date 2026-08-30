#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-double-luna-confirm15-20260830
root=$repo/eval_out/qwen38_double_luna_confirm15_skill_c8_gh200a_20260830
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
baseline=$bundle/prepared/baseline_primary_submission.json
baseline_manifest=$bundle/prepared/baseline_primary_manifest.json
panel=$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_double_luna_confirm15_goal_plan_20260830.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
finalizer=$bundle/scripts/finalize_remote_gh200a_qwen38_double_luna_confirm15_20260830.sh
status=$repo/eval_out/qwen38_double_luna_confirm15_20260830.status

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -x "$runner" && -x "$finalizer" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 2a986a514e0e759130fbf8539fd2c7768f36c77bb40c4530c3555db9646f567b ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == f59e59dfcd085736c3592aa9b6a13372dd0d051a1bbe4df2508fca102816780e ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == 5ba575db1fb877400e00ae4ee42ee4b71bc7b76a81e8fde9c31fe2b5175198a0 ]]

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
  '/scripts/eval_qwen38_opsd_merged_adapter_dev8\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator or trainer is active: $pattern" >&2
    exit 17
  fi
done

curl -fsS http://127.0.0.1:8000/health >/dev/null
curl -fsS http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; p=json.load(sys.stdin); assert any(x.get("id")=="qwen38-nvfp4" for x in p.get("data",[]))'

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
{
  printf 'generated_at=%s\n' "$(date -Is)"
  printf 'host=%s\nmodel=qwen38-nvfp4\n' "$(hostname)"
  printf 'goal=luna_5.5_to_at_least_11.0_of_15\n'
  printf 'task_count=15\nquery_count=25\nconcurrency=8\n'
  printf 'baseline_primary_sha256=5ba575db1fb877400e00ae4ee42ee4b71bc7b76a81e8fde9c31fe2b5175198a0\n'
  printf 'solution_file_available_to_generation=false\n'
  sha256sum "$baseline" "$baseline_manifest" "$panel" "$plan" "$runner" "$finalizer"
} >"$root/PROVENANCE_START.txt"

set +e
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
  --stage-timeout 1800 \
  --max-unmodified-solver-steps 6 \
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
finalizer_status=99
if [[ $runner_status -eq 0 && -s "$root/final.records.json" && -s "$root/submission.json" ]]; then
  set +e
  "$finalizer"
  finalizer_status=$?
  set -e
fi
printf 'runner_status=%s\nfinalizer_status=%s\nfinished_at=%s\n' \
  "$runner_status" "$finalizer_status" "$(date -Is)" >"$status"
if [[ $runner_status -eq 0 && $finalizer_status -eq 0 ]]; then
  printf '%s\n' "$(date -Is)" >"$repo/eval_out/qwen38_double_luna_confirm15_20260830.COMPLETE"
  exit 0
fi
exit 1
