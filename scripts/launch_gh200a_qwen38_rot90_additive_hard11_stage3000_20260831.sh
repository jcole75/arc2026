#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-rot90-additive-hard11-stage3000-20260831
root=$repo/eval_out/qwen38_rot90_additive_hard11_stage3000_c8_gh200a_20260831
status=$repo/eval_out/qwen38_rot90_additive_hard11_stage3000_c8_gh200a_20260831.status
challenges=$bundle/prepared/rot90_challenges.json
baseline=$bundle/prepared/empty_submission.json
panel=$bundle/prepared/hard11_panel.json
plan=$bundle/docs/experiments/qwen38_rot90_additive_hard11_stage3000_gh200a_plan_20260831.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
inverse=$bundle/scripts/inverse_rot90_opencode_run_20260831.py
tasks=3dc255db,4c416de3,581f7754,78332cb0,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc,e12f9a14,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
fail() {
  rc=$?
  printf 'rc=%s\nfailed_at=%s\n' "$rc" "$(date -Is)" >"$status"
  if [[ -d "$root" ]]; then
    printf '%s\n' "$(date -Is)" >"$root/FAILED"
  fi
  exit "$rc"
}
trap fail ERR

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 7e2556ac86f0b31d86b93dd9c9f4212847c5ab25839e2d77bc6b2b89b2106369 ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == af57cda09e914a1afb63f7afe1b51b37f952970d56b957b249c2681a4953648e ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 5b73fbdd23709d89142f9e815ea46eee71d3167d8fcd49b9bbe193aaca2a2ac5 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 149f801624688b8f9a2b827b80e7a4649932d6f15539ee626e30f8f9d0f72339 ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == 92a92f41edca245f0f2d815bfda3cc0a8f02cf0e734808fe958b7c0f4c7f5c49 ]]
if find "$bundle" -type f \( -iname '*solution*' -o -iname '*label*' \) -print -quit | grep -q .; then
  say 'live bundle unexpectedly contains a solution/label file' >&2
  exit 12
fi

python3 - "$panel" "$plan" "$challenges" <<'PY'
import json, sys
panel, plan, challenges = [json.load(open(path)) for path in sys.argv[1:]]
expected = plan["panel"]["task_ids"]
if panel["dev_task_ids"] != expected or len(expected) != 11:
    raise SystemExit("panel/plan mismatch")
if sum(len(challenges[t]["test"]) for t in expected) != 20:
    raise SystemExit("query-count mismatch")
if panel.get("generation_solution_file_available") is not False:
    raise SystemExit("label-safety declaration failed")
for task_id in expected:
    if any("output" in row for row in challenges[task_id]["test"]):
        raise SystemExit(f"test label leaked into transformed challenge: {task_id}")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen35_arc_opsd_lora\.py' \
  '/scripts/run_qwen38_light_ttt_airv\.py' \
  '/scripts/run_qwen38_nested_loo_ttt_airv\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator/trainer is active: $pattern" >&2
    exit 17
  fi
done

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
grep -Eq 'vllm:num_requests_running\{[^}]*\} 0\.0' <<<"$metrics"
grep -Eq 'vllm:num_requests_waiting\{[^}]*\} 0\.0' <<<"$metrics"
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

mkdir -p "$root"
cp "$bundle/dashboard_settings.json" "$root/dashboard_settings.json"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-rot90-additive-hard11-stage3000-gh200a-v1\n'
  printf 'task_count=11\nquery_count=20\nconcurrency=8\n'
  printf 'difficulty_selected=true\nunbiased_holdout_estimate=false\n'
  printf 'generation_view=rot90\ncandidate_inverse_view=rot270\n'
  printf 'solution_file_available_to_generation=false\nprompt_only_test_inputs=true\n'
  sha256sum "$baseline" "$panel" "$plan" "$challenges" "$runner" "$inverse"
} >"$root/PROVENANCE_START.txt"

set +e
timeout --signal=TERM --kill-after=60 7800 \
  env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$baseline" \
  --output "$root/raw_submission.json" \
  --records-output "$root/raw_records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 3000 \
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
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
runner_status=${PIPESTATUS[0]}
set -e

if [[ "$runner_status" -ne 0 ]]; then
  exit "$runner_status"
fi
if [[ ! -s "$root/raw_submission.json" || ! -s "$root/raw_records.json" ]]; then
  say 'runner returned success without both required output files' >&2
  exit 18
fi
cp --reflink=auto "$root/raw_records.json" "$root/raw_final.records.json"
python3 "$inverse" \
  --submission-in "$root/raw_submission.json" \
  --records-in "$root/raw_final.records.json" \
  --submission-out "$root/submission.json" \
  --records-out "$root/final.records.json"
printf '%s\n' "$(date -Is)" >"$root/GENERATION_COMPLETE"
trap - ERR
printf 'runner_status=0\nfinished_at=%s\n' "$(date -Is)" >"$status"
