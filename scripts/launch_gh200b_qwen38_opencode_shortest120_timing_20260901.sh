#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-shortest120-timing-20260901
root=$repo/eval_out/qwen38_opencode_shortest120_timing_c8_gh200b_20260901
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
baseline=$bundle/prepared/empty_baseline.json
panel=$bundle/docs/experiments/qwen38_opencode_shortest120_panels_20260901.json
plan=$bundle/docs/experiments/qwen38_opencode_shortest120_timing_plan_20260901.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
on_exit() {
  rc=$?
  if [[ -d "$root" && "$rc" -ne 0 ]]; then
    printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 ]]
[[ "$(sha256sum "$baseline" | awk '{print $1}')" == a42fee902e0db977a3afaf1566f2b8090d7efb66f0f911bca4645220328879f9 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == bf135353941f52c0387837f3c9ae4eaa27f9211438c79d0f81cbd139e78041e8 ]]

curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | grep -q '"id":"qwen38-nvfp4"'
running=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2}')
waiting=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2}')
[[ "$running" == 0.0 && "$waiting" == 0.0 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

mkdir -p "$root"
cp "$plan" "$root/plan.json"
cp "$panel" "$root/panel.json"
cp "$bundle/prepared/analysis.json" "$root/prelaunch_analysis.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

run_arm() {
  arm=$1
  panel_name=$2
  arm_root=$root/$arm
  mkdir "$arm_root"
  started=$(date +%s.%N)
  date -Is >"$arm_root/STARTED"
  set +e
  timeout --signal=TERM --kill-after=60 9000 \
    env PYTHONPATH="$bundle" python3 -u "$runner" \
      --challenges "$challenges" \
      --nvarc-submission "$baseline" \
      --output "$arm_root/submission.json" \
      --records-output "$arm_root/records.json" \
      --scratch-root "$arm_root/scratch" \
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
      --deadline-seconds 8400 \
      --final-buffer-seconds 60 \
      --task-panel-manifest "$panel" \
      --task-panel "$panel_name" \
      --prompt-only-test-inputs \
      --opencode-bin /home/ubuntu/.opencode/bin/opencode \
      --bwrap-bin /usr/bin/bwrap \
      --opencode-sandbox \
      --sandbox-network-mode isolated \
      >"$arm_root/run.log" 2>&1
  rc=$?
  set -e
  ended=$(date +%s.%N)
  printf '%s\n' "$rc" >"$arm_root/RUNNER_EXIT_CODE"
  [[ "$rc" == 0 ]]
  cp --reflink=auto "$arm_root/records.json" "$arm_root/final.records.json"
  python3 - "$arm_root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "started_unix": float(sys.argv[2]),
            "ended_unix": float(sys.argv[3]),
            "wall_seconds": float(sys.argv[3]) - float(sys.argv[2]),
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
)
PY
  date -Is >"$arm_root/GENERATION_COMPLETE"
  say "$arm complete"
}

run_arm shortest30_overall dev
run_arm shortest30_single_query confirm
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
trap - EXIT
say "both shortest120 timing arms complete"
