#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/arc2026

label="arc_holdout30_opencode_nvfp4_tune8_code16k_noreconcile_c8_20260826"
out="/home/ubuntu/arc2026/eval_out"
old_empty="$out/arc_holdout30_opencode_nvfp4_taskgroup_precommit_fixed_c30_20260826.empty_nvarc.json"
challenges="/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
pid_path="$out/$label.pid"

if [[ -s "$pid_path" ]] && kill -0 "$(<"$pid_path")" 2>/dev/null; then
  echo "refusing duplicate launch; active PID $(<"$pid_path")" >&2
  exit 1
fi
if [[ ! -s "$old_empty" || ! -s "$challenges" ]]; then
  echo "required challenge or empty-primary fixture is missing" >&2
  exit 1
fi

# The launcher immediately execs Python, so this remains the evaluator PID.
printf '%s\n' "$$" > "$pid_path"

exec env PYTHONPATH=. /usr/bin/python3 -u scripts/run_nvarc_opencode_fallback.py \
  --challenges "$challenges" \
  --nvarc-submission "$old_empty" \
  --output "$out/$label.submission.json" \
  --records-output "$out/$label.records.json" \
  --scratch-root "$out/scratch_$label" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --context-size 65536 \
  --output-limit 16384 \
  --stage-timeout 1200 \
  --precommit-timeout 600 \
  --recovery-timeout 600 \
  --final-candidate-timeout 600 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 4096 \
  --precommit-output-limit 8192 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --concurrency 8 \
  --allowed-task-ids 36a08778,4a21e3da,53fb4810,7b0280bc,409aa875,3dc255db,d35bdbdc,16b78196 \
  --opencode-sandbox \
  --sandbox-network-mode isolated
