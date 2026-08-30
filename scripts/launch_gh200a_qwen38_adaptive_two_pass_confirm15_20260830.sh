#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=${QWEN38_ADAPTIVE_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-adaptive-two-pass-confirm15-20260830}
source_bundle=${QWEN38_ADAPTIVE_SOURCE_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-opencode-adaptive-two-pass-holdout8-20260829}
root=${QWEN38_ADAPTIVE_ROOT:-$repo/eval_out/qwen38_27b_nvfp4_adaptive_two_pass_confirm15_c8_gh200a_20260830}
plan=${QWEN38_ADAPTIVE_PLAN:-$bundle/docs/experiments/qwen38_adaptive_two_pass_confirm15_gh200a_plan_20260830.json}
panel=${QWEN38_ADAPTIVE_PANEL:-$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json}
panel_name=${QWEN38_ADAPTIVE_PANEL_NAME:-dev}
runner=$source_bundle/scripts/run_nvarc_opencode_fallback.py
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
nvarc=$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
status=${QWEN38_ADAPTIVE_STATUS:-$repo/eval_out/qwen38_adaptive_two_pass_confirm15_20260830.status}
expected_panel_sha=${QWEN38_ADAPTIVE_EXPECTED_PANEL_SHA:-2a986a514e0e759130fbf8539fd2c7768f36c77bb40c4530c3555db9646f567b}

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
[[ -s "$bundle/SHA256SUMS" && -s "$source_bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$source_bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$runner" | awk '{print $1}')" == ab9197d552c32936c766eee999a92960a8a1bdac5571e97dcb7663e4a69228bb ]]
[[ "$(sha256sum "$source_bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == 0adc540e1eabd5c31e65477af1bbc586707b3700a566e3777b8176c02a255bb1 ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$nvarc" | awk '{print $1}')" == 50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e ]]

python3 - "$plan" "$panel" "$panel_name" "$tasks" "$challenges" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
panel = json.load(open(sys.argv[2], encoding="utf-8"))
panel_name = sys.argv[3]
task_spec = sys.argv[4]
challenges = json.load(open(sys.argv[5], encoding="utf-8"))
tasks = task_spec.split(",")
assert plan["panel"]["task_ids"] == tasks == panel[f"{panel_name}_task_ids"]
assert plan["panel"]["selection_used_solution_labels"] is False
assert panel.get("protocol") in {
    "arc2-label-free-paired-panels-v1",
    "arc2-label-free-paired-panels-v2",
}
if "selection_used_solution_labels" in panel:
    assert panel["selection_used_solution_labels"] is False
assert len(tasks) == 15
assert sum(len(challenges[task_id]["test"]) for task_id in tasks) == 25
assert plan["settings"]["mode"] == "adaptive_two_pass"
assert plan["settings"]["first_variant"] == "medium"
assert plan["settings"]["second_variant"] == "xhigh"
assert plan["settings"]["prompt_only_test_inputs"] is True
assert plan["settings"]["sandbox_network_mode"] == "isolated"
for task_id in tasks:
    for row in challenges[task_id]["test"]:
        assert set(row) == {"input"}
PY

if pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[r]un_qwen38_light_ttt_airv\.py' | grep -q .; then
  say 'another evaluator or trainer is active; refusing launch' >&2
  exit 17
fi
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))'
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true

mkdir -p "$root"
{
  printf 'generated_at=%s\nhost=%s\n' "$(date -Is)" "$(hostname)"
  printf 'protocol=qwen38-adaptive-two-pass-confirm15-gh200a-v1\n'
  printf 'task_ids=%s\ntask_count=15\nquery_count=25\npanel_name=%s\n' "$tasks" "$panel_name"
  printf 'solution_file_available_to_generation=false\nprompt_only_test_inputs=true\n'
  printf 'concurrency=8\ncontext_size=65536\noutput_limit=32768\n'
  sha256sum "$plan" "$panel" "$challenges" "$nvarc" "$runner" \
    "$source_bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$source_bundle/src/modules/nvarc_opencode_ensemble.py" \
    "$source_bundle/src/modules/opencode_arc_runner.py" \
    "$source_bundle/scripts/arc_eval_parse.py" "$source_bundle/src/modules/arc_tools.py"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"

set +e
env PYTHONPATH="$source_bundle" python3 -u "$runner" \
  --challenges "$challenges" \
  --nvarc-submission "$nvarc" \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh \
  --adaptive-first-variant medium \
  --adaptive-second-variant xhigh \
  --adaptive-first-stage-timeout 900 \
  --adaptive-second-stage-timeout 900 \
  --adaptive-first-max-agent-steps 12 \
  --adaptive-second-max-agent-steps 0 \
  --adaptive-first-reasoning-budget 4096 \
  --adaptive-second-min-remaining-seconds 60 \
  --context-size 65536 \
  --output-limit 32768 \
  --stage-timeout 1800 \
  --max-unmodified-solver-steps 10 \
  --structured-synthesis-prompt \
  --detailed-training-feedback \
  --no-write-rescue-timeout 0 \
  --precommit-timeout 1 \
  --recovery-timeout 1 \
  --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 \
  --reconcile-timeout 900 \
  --precommit-reasoning-budget 4096 \
  --precommit-output-limit 1 \
  --direct-output-limit 8192 \
  --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 \
  --airv-mode adaptive_two_pass \
  --solver-tool-first \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 3720 \
  --final-buffer-seconds 60 \
  --task-panel-manifest "$panel" \
  --task-panel "$panel_name" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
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
