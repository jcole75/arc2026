#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-arc2-skill-v2-disjoint8-ab-20260829
control_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_control_c4_gh200a_20260829
skill_root=$repo/eval_out/qwen38_27b_nvfp4_arc2_skill_v2_disjoint8_skill_c4_gh200a_20260829
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
panel=$bundle/docs/experiments/arc2_skill_v2_disjoint8_panel_20260829.json
plan=$bundle/docs/experiments/qwen38_arc2_skill_v2_disjoint8_ab_plan_20260829.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
remote_finalizer=$bundle/scripts/finalize_remote_gh200a_qwen38_arc2_skill_v2_disjoint8_ab_20260829.sh
old_service=arc-gh200a-qwen38-arc2-skill-v1-disjoint8-ab-20260829.service

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$control_root" && ! -e "$skill_root" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$challenges" && -s "$nvarc" && -s "$panel" && -s "$plan" ]]
[[ -x "$remote_finalizer" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]

if systemctl --user is-active --quiet "$old_service"; then
  printf 'old invalid skill-v1 waiter is still active; refusing v2 launch\n' >&2
  exit 13
fi

python3 - "$panel" "$plan" "$challenges" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel_path, plan_path, challenges_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
if panel.get("protocol") != "arc2-label-free-paired-panels-v2":
    raise SystemExit("unsupported v2 panel protocol")
if panel.get("source", {}).get("sha256") != hashlib.sha256(challenges_path.read_bytes()).hexdigest():
    raise SystemExit("panel challenge SHA-256 mismatch")
if plan.get("panel", {}).get("manifest_sha256") != hashlib.sha256(panel_path.read_bytes()).hexdigest():
    raise SystemExit("plan panel-manifest SHA-256 mismatch")
task_ids = [str(value) for value in panel.get("dev_task_ids") or []]
if plan.get("panel", {}).get("task_ids") != task_ids:
    raise SystemExit("plan and frozen panel task IDs differ")
if len(task_ids) != 8 or len(set(task_ids)) != 8 or any(task_id not in challenges for task_id in task_ids):
    raise SystemExit("v2 panel task IDs are invalid")
if sum(len((challenges[task_id].get("test") or [])) for task_id in task_ids) != 13:
    raise SystemExit("v2 panel query count mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("v2 panel is not label-free")
PY

/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen35_arc_opsd_lora\.py' \
  '/scripts/eval_qwen38_opsd_merged_adapter_dev8\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    printf 'another evaluator or trainer is active (%s)\n' "$pattern" >&2
    exit 1
  fi
done

run_arm() {
  local arm=$1
  local root=$2
  shift 2
  mkdir -p "$root"
  {
    printf 'generated_at=%s\n' "$(date -Is)"
    printf 'host=%s\narm=%s\n' "$(hostname)" "$arm"
    printf 'context_size=65536\noutput_limit=32768\nstage_timeout=1800\n'
    printf 'concurrency_per_arm=4\ntotal_concurrency=8\n'
    printf 'max_unmodified_solver_steps=6\nstop_on_training_pass=false\n'
    printf 'max_unmodified_solver_steps_semantics=six completed step_finish turns while solver.py remains byte-identical to the seeded stub\n'
    printf 'sandbox=bubblewrap\nsandbox_network_mode=isolated\n'
    printf 'panel_manifest=%s\n' "$panel"
    sha256sum "$challenges" "$nvarc" "$panel" "$plan" "$runner" "$static_audit" "$remote_finalizer"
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
    --single-code-only \
    --code-only-phase2-prompt \
    --job-order visible-sjf \
    --concurrency 4 \
    --deadline-seconds 4200 \
    --final-buffer-seconds 60 \
    --task-panel-manifest "$panel" \
    --task-panel dev \
    --prompt-only-test-inputs \
    --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox \
    --sandbox-network-mode isolated \
    "$@" \
    2>&1 | tee "$root/run.log"
}

run_arm control "$control_root" &
control_pid=$!
run_arm skill_v2 "$skill_root" --structured-synthesis-prompt &
skill_pid=$!
printf 'control_pid=%s\nskill_pid=%s\n' "$control_pid" "$skill_pid" \
  >"$repo/eval_out/qwen38_arc2_skill_v2_disjoint8_ab.pids"

set +e
wait "$control_pid"
control_status=$?
wait "$skill_pid"
skill_status=$?
set -e

for root in "$control_root" "$skill_root"; do
  if [[ -s "$root/records.json" ]]; then
    cp --reflink=auto "$root/records.json" "$root/final.records.json"
  fi
done

finalizer_status=99
if [[ $control_status -eq 0 && $skill_status -eq 0 ]]; then
  set +e
  "$remote_finalizer"
  finalizer_status=$?
  set -e
fi
printf 'control_status=%s\nskill_status=%s\nfinalizer_status=%s\nfinished_at=%s\n' \
  "$control_status" "$skill_status" "$finalizer_status" "$(date -Is)" \
  >"$repo/eval_out/qwen38_arc2_skill_v2_disjoint8_ab.status"
if [[ $control_status -eq 0 && $skill_status -eq 0 && $finalizer_status -eq 0 ]]; then
  printf '%s\n' "$(date -Is)" >"$repo/eval_out/qwen38_arc2_skill_v2_disjoint8_ab.COMPLETE"
  exit 0
fi
exit 1
