#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-second-attempt-dev15-20260830
root=$repo/eval_out/qwen38_primary_preserving_second_attempt_dev15_c8_gh200b_20260830
status=$repo/eval_out/qwen38_second_attempt_dev15_20260830.status
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
baseline=$bundle/prepared/baseline_primary_submission.json
baseline_manifest=$bundle/prepared/baseline_primary_manifest.json
panel=$bundle/docs/experiments/arc2_holdout30_label_free_panels_v1.json
plan=$bundle/docs/experiments/qwen38_second_attempt_dev15_gh200b_plan_20260830.json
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
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == 339d83930e65a014c80464efb8dd9474e813cafeda9f33865953c8841300bcb7 ]]
[[ "$(sha256sum "$baseline_manifest" | awk '{print $1}')" == c92a671da1b56b87fcf969b9bf56fb2efbc359467ba6b14e9f60976ff9a6e691 ]]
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
    raise SystemExit("dev15 query count mismatch")
if manifest.get("solution_file_read") is not False or manifest.get("query_count") != 25:
    raise SystemExit("label-safety or query-count assertion failed")
candidate_keys = {(row["task_id"], row["test_index"]) for row in manifest["candidates"]}
missing_keys = {(row["task_id"], row["test_index"]) for row in manifest["missing_primary"]}
if len(candidate_keys) != 24 or missing_keys != {("f560132c", 0)}:
    raise SystemExit("primary manifest contract mismatch")
for task_id in task_ids:
    for test_index, row in enumerate(baseline[task_id]):
        key = (task_id, test_index)
        if row.get("attempt_2") != [[0]]:
            raise SystemExit(f"attempt_2 is not empty: {key}")
        if key in candidate_keys and row.get("attempt_1") == [[0]]:
            raise SystemExit(f"valid primary is missing: {key}")
        if key in missing_keys and row.get("attempt_1") != [[0]]:
            raise SystemExit(f"missing primary was unexpectedly populated: {key}")
PY

/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[r]un_qwen38_light_ttt_airv\.py' | grep -q .; then
  say 'another evaluator or trainer is active; refusing launch' >&2
  exit 17
fi
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-primary-preserving-second-attempt-dev15-gh200b-v1\n'
  printf 'task_count=15\nquery_count=25\nconcurrency=8\npanel_name=dev\n'
  printf 'preserved_primary_candidates=24\nmissing_primary_candidates=1\n'
  printf 'solution_file_available_to_generation=false\nprompt_only_test_inputs=true\n'
  sha256sum "$baseline" "$baseline_manifest" "$panel" "$plan" "$runner" \
    "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$bundle/src/modules/nvarc_opencode_ensemble.py" \
    "$bundle/src/modules/opencode_arc_runner.py" \
    "$bundle/scripts/arc_eval_parse.py" "$bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"

set +e
timeout --signal=TERM --kill-after=60 7800 \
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
if [[ "$runner_status" == 0 && -s "$root/final.records.json" && -s "$root/submission.json" ]]; then
  printf '%s\n' "$(date -Is)" >"$root/GENERATION_COMPLETE"
  trap - EXIT
  printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
  exit 0
fi
exit "$runner_status"
