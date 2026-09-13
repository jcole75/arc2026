#!/usr/bin/env bash
set -euo pipefail

root=${CODEPILOT_EVAL_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_codepilot_eval15_20260912}
source_bundle=/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/bundle
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python

"$python" - "$root" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
plan = json.loads((root / 'PLAN.json').read_text())
challenge_bytes = (root / 'challenges.json').read_bytes()
challenges = json.loads(challenge_bytes)
assert len(challenges) == 15 and set(challenges) == set(plan['task_ids'])
assert hashlib.sha256(challenge_bytes).hexdigest() == plan['challenge_sha256']
assert all(all(set(query) == {'input'} for query in task['test'])
           for task in challenges.values())
assert plan['query_labels_deployed'] is False
assert not (root / 'RUN_STARTED').exists(), 'immutable eval run already started'
(root / 'RUN_STARTED').write_text('started\n')
PY

exec timeout --signal=TERM --kill-after=30s 3600 \
  "$python" -u "$source_bundle/scripts/run_nvarc_opencode_fallback.py" \
  --single-code-only --airv-mode single --prompt-only-test-inputs \
  --board-encoding lowercase --context-size 32768 --output-limit 8192 \
  --opencode-variant xhigh --autonomous-artifact-contract \
  --detailed-training-feedback --concurrency 4 \
  --deadline-seconds 0 --final-buffer-seconds 0 \
  --challenges "$root/challenges.json" \
  --nvarc-submission "$root/empty_baseline.json" \
  --output "$root/submission.json" --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8042 --model-id diffusiongemma-codepilot \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap --opencode-sandbox \
  --sandbox-network-mode isolated --disable-runtime-recovery \
  --disable-direct-candidates --no-task-timeout \
  --stop-on-training-pass --solver-tool-first
