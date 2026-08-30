#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v1-disjoint8-ab-retry1-20260829
control_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_control_c4_gh200a_20260829
skill_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v1_disjoint8_skill_c4_gh200a_20260829
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
plan=$bundle/docs/experiments/qwen38_arc2_skill_v1_disjoint8_ab_plan_20260829.json
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,446ef5d2,4a21e3da

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$control_root" ]]
[[ ! -e "$skill_root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]
[[ "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(",".join(d["panel"]["task_ids"]))' "$plan")" == "$tasks" ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
if pgrep -f '/scripts/run_nvarc_opencode_fallback.py' >/dev/null \
  || pgrep -f '/scripts/orchestrate_opencode_experiment_queue.py' >/dev/null \
  || pgrep -f '/scripts/train_qwen35_arc_opsd_lora.py' >/dev/null \
  || pgrep -f '/scripts/eval_qwen38_opsd_merged_adapter_dev8.py' >/dev/null; then
  printf 'another evaluator or trainer is active\n' >&2
  exit 1
fi

run_arm() {
  local arm=$1
  local root=$2
  shift 2
  mkdir -p "$root"
  {
    printf 'generated_at=%s\n' "$(date -Is)"
    printf 'host=%s\n' "$(hostname)"
    printf 'arm=%s\n' "$arm"
    printf 'tasks=%s\n' "$tasks"
    printf 'context_size=65536\noutput_limit=32768\nstage_timeout=1800\n'
    printf 'concurrency_per_arm=4\ntotal_concurrency=8\n'
    printf 'sandbox=bubblewrap\nsandbox_network_mode=isolated\n'
    printf 'bundle=%s\n' "$bundle"
    sha256sum "$challenges" "$nvarc" "$plan" "$runner"
    PYTHONPATH="$bundle" python3 - "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" <<'PY'
import importlib.util
import json
import sys
spec = importlib.util.spec_from_file_location("protocol", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print("arc2_agent_skill=" + json.dumps({
    "version": module.ARC2_AGENT_SKILL_VERSION,
    "sha256": module.ARC2_AGENT_SKILL_SHA256,
}, sort_keys=True))
PY
  } >"$root/PROVENANCE_START.txt"
  printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

  env PYTHONPATH="$bundle" python3 -u "$runner" \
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
    --output-limit 32768 \
    --stage-timeout 1800 \
    --max-unmodified-solver-steps 10 \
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
    --single-code-only \
    --code-only-phase2-prompt \
    --job-order visible-sjf \
    --concurrency 4 \
    --deadline-seconds 4200 \
    --final-buffer-seconds 60 \
    --allowed-task-ids "$tasks" \
    --prompt-only-test-inputs \
    --stop-on-training-pass \
    --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox \
    --sandbox-network-mode isolated \
    "$@" \
    2>&1 | tee "$root/run.log"
}

run_arm control "$control_root" &
control_pid=$!
run_arm skill_v1 "$skill_root" --structured-synthesis-prompt &
skill_pid=$!
printf 'control_pid=%s\nskill_pid=%s\n' "$control_pid" "$skill_pid" >"$repo/eval_out/qwen38_arc2_skill_v1_disjoint8_ab.pids"

set +e
wait "$control_pid"
control_status=$?
wait "$skill_pid"
skill_status=$?
set -e

for root in "$control_root" "$skill_root"; do
  if [[ -s "$root/records.json" ]]; then
    cp "$root/records.json" "$root/final.records.json"
  fi
done
printf 'control_status=%s\nskill_status=%s\nfinished_at=%s\n' \
  "$control_status" "$skill_status" "$(date -Is)" \
  >"$repo/eval_out/qwen38_arc2_skill_v1_disjoint8_ab.status"
if [[ $control_status -eq 0 && $skill_status -eq 0 ]]; then
  printf '%s\n' "$(date -Is)" >"$repo/eval_out/qwen38_arc2_skill_v1_disjoint8_ab.COMPLETE"
  exit 0
fi
exit 1
