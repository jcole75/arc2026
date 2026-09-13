#!/usr/bin/env bash
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_codepilot_rg_smoke1_20260912
source_bundle=/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/bundle
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python

"$python" - "$root" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
tasks = json.loads((root / 'challenges.json').read_text())
assert len(tasks) == 1
assert all(all(set(query) == {'input'} for query in task['test'])
           for task in tasks.values())
assert not (root / 'RUN_STARTED').exists()
(root / 'RUN_STARTED').write_text('started\n')
PY

exec timeout --signal=TERM --kill-after=30s 300 \
  "$python" -u "$source_bundle/scripts/run_nvarc_opencode_fallback.py" \
  --single-code-only --airv-mode single --prompt-only-test-inputs \
  --board-encoding lowercase --context-size 32768 --output-limit 8192 \
  --opencode-variant xhigh --autonomous-artifact-contract \
  --detailed-training-feedback --concurrency 1 \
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
