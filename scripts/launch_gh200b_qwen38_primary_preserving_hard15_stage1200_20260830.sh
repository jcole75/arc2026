#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-primary-preserving-hard15-stage1200-20260830
root=$repo/eval_out/qwen38_primary_preserving_hard15_stage1200_c8_gh200b_20260830
status=$repo/eval_out/qwen38_primary_preserving_hard15_stage1200_20260830.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
baseline=$bundle/prepared/baseline_primary_submission.json
baseline_manifest=$bundle/prepared/baseline_primary_manifest.json
panel=$bundle/prepared/hard15_panel.json
plan=$bundle/docs/experiments/qwen38_primary_preserving_hard15_stage1200_gh200b_plan_20260830.json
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
[[ "$(sha256sum "$panel" | awk '{print $1}')" == e0b35d763e9e5fb29ffbf1aed31efef0882cecf5fac25887503c6fb3e0f16ca2 ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 438b15fd061a562a052600850fcc0fa8547f2144637a43ebf61f8f0cead82966 ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == 4ffe373306432ab6cae17acf992de8ba5c95965f5a192f6d2881e12b16a4b5f3 ]]
[[ "$(sha256sum "$baseline_manifest" | awk '{print $1}')" == 23518fb09523be5c95480debfade05c3c40bd3888133435a2ab80061b523cc5f ]]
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
if sum(len(challenges[t]["test"]) for t in task_ids) != 27:
    raise SystemExit("hard15 query count mismatch")
if manifest.get("solution_file_read_for_generation") is not False:
    raise SystemExit("generation label-safety assertion failed")
if manifest.get("attempt_1_candidate_count") != 27 or manifest.get("attempt_2_placeholder_count") != 27:
    raise SystemExit("baseline candidate-count contract mismatch")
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

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
cp "$bundle/dashboard_settings.json" "$root/dashboard_settings.json"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-primary-preserving-hard15-stage1200-gh200b-v1\n'
  printf 'task_count=15\nquery_count=27\nconcurrency=8\npanel_name=hard15\n'
  printf 'difficulty_selected=true\nunbiased_holdout_estimate=false\n'
  printf 'stage_timeout_seconds=1200\n'
  printf 'preserved_primary_candidates=27\nempty_attempt_2_candidates=27\n'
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
