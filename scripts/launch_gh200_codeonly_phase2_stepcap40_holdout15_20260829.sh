#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 HOST_LABEL OUTPUT_LIMIT STAGE_TIMEOUT ROOT_SLUG" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
host_label=$1
output_limit=$2
stage_timeout=$3
root_slug=$4
[[ "$host_label" =~ ^gh200[ab]$ ]] || usage
[[ "$output_limit" == 30000 || "$output_limit" == 32768 ]] || usage
[[ "$stage_timeout" == 3600 ]] || usage
[[ "$root_slug" =~ ^[a-zA-Z0-9_-]+$ ]] || usage

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-stepcap40-20260829
root=$repo/eval_out/$root_slug
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
protocol=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
harness=$bundle/src/modules/opencode_arc_runner.py
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 636a954f1051be707c1417e4dd0dcf48ee7389feebcb9eb30742e319f9771180 ]]
[[ "$(sha256sum "$protocol" | awk '{print $1}')" == 3ebcca5ab786e0a780136ccf78b0f1186e4fdb8fd34c9e77945e8dcee7ad1dbf ]]
[[ "$(sha256sum "$harness" | awk '{print $1}')" == 4f40f6d5e75b0184a996d1393d1f4457b0a114624f333063f24973fd495e6b20 ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' \
  | grep -v 'pgrep -af' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 1
fi

mkdir -p "$root"
python3 - "$root/PROVENANCE_START.txt" "$host_label" "$output_limit" "$stage_timeout" "$tasks" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import sys

path, host_label, output_limit, stage_timeout, tasks = sys.argv[1:]
Path(path).write_text(
    "\n".join(
        [
            f"generated_at={datetime.now(timezone.utc).isoformat()}",
            f"host_label={host_label}",
            "purpose=prospective matched holdout15 test of a label-free 40-completed-turn OpenCode cap",
            f"tasks={tasks}",
            "context_size=65536",
            "reasoning_budget=8192",
            f"output_limit={output_limit}",
            f"stage_timeout={stage_timeout}",
            "max_agent_steps=40",
            "single_code_only=true",
            "code_only_phase2_prompt=true",
            "concurrency=8",
            "job_order=visible-sjf",
            "deadline_seconds=10800",
            "sandbox_network_mode=isolated",
            "bundle=/home/ubuntu/arc2026-staged/qwen38-stepcap40-20260829",
            "",
        ]
    )
)
PY
sha256sum "$challenges" "$nvarc" "$runner" "$protocol" "$harness" >>"$root/PROVENANCE_START.txt"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

exec env PYTHONPATH="$bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$nvarc" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --context-size 65536 \
  --output-limit "$output_limit" \
  --stage-timeout "$stage_timeout" \
  --max-agent-steps 40 \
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
  --single-code-only \
  --code-only-phase2-prompt \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 10800 \
  --final-buffer-seconds 60 \
  --allowed-task-ids "$tasks" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode isolated \
  2>&1 | tee "$root/run.log"
