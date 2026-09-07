#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=${NESTED_LOO_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-nested-loo-ttt-airv4-20260830}
host_tag=${NESTED_LOO_HOST_TAG:-gh200a}
root=$repo/eval_out/qwen38_nested_loo_ttt_airv4_bf16_first4_${host_tag}_20260830
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
model_marker=$model/SNAPSHOT_COMPLETE.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
panel=$bundle/docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_nested_loo_ttt_airv4_bf16_gh200a_plan_20260830.json
runner=$bundle/scripts/run_qwen38_nested_loo_ttt_airv.py
scorer=$bundle/scripts/score_qwen38_nested_loo_ttt_airv.py
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
production_container=${NESTED_LOO_PRODUCTION_CONTAINER:-qwen38-opencode-precommit-fixed-c30}
task_ids=4c416de3,581f7754,62593bfd,7666fa5d

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
production_stopped=0

restore_production() {
  [[ "$production_stopped" == 1 ]] || return 0
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" != true ]]; then
    sudo -n docker start "$production_container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 \
      && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
        | python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)' 2>/dev/null; then
      production_stopped=0
      say 'production vLLM restored and verified'
      return 0
    fi
    sleep 2
  done
  return 1
}

on_exit() {
  local rc=$?
  if [[ "$production_stopped" == 1 ]]; then
    restore_production || true
  fi
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" && -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$model_marker" | awk '{print $1}')" == 4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]

python3 - "$panel" "$plan" "$challenges" "$bundle" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

panel, plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:4])
bundle = Path(sys.argv[4])
expected = ["4c416de3", "581f7754", "62593bfd", "7666fa5d"]
if panel.get("task_ids") != expected or plan.get("panel", {}).get("task_ids") != expected:
    raise SystemExit("frozen panel mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel selection is not label-free")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 6:
    raise SystemExit("query-count mismatch")
for task_id in expected:
    for row in challenges[task_id]["test"]:
        if set(row) != {"input"}:
            raise SystemExit("test output key present in challenge projection")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

source = plan["source_sha256"]
checks = {
    "runner": bundle / "scripts/run_qwen38_nested_loo_ttt_airv.py",
    "scorer": bundle / "scripts/score_qwen38_nested_loo_ttt_airv.py",
    "nested_module": bundle / "src/modules/qwen38_nested_loo_ttt.py",
    "light_module": bundle / "src/modules/qwen38_light_ttt_airv.py",
    "shared_runner": bundle / "scripts/run_qwen38_light_ttt_airv.py",
    "shared_scorer": bundle / "scripts/score_qwen38_light_ttt_airv.py",
    "arc_tools": bundle / "src/modules/arc_tools.py",
    "panel": bundle / "docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json",
}
for key, path in checks.items():
    if sha(path) != source[key]:
        raise SystemExit(f"source hash mismatch: {key}")
PY

for pattern in \
  '/run_qwen38_nested_loo_ttt_airv\.py' \
  '/run_qwen38_light_ttt_airv\.py' \
  '/train_qwen35_arc_opsd_lora\.py' \
  '/run_nvarc_opencode_fallback\.py' \
  '/orchestrate_opencode_experiment_queue\.py'; do
  if pgrep -af "$pattern" | grep -v 'pgrep -af' | grep -q .; then
    say "refusing launch because known work is active: $pattern" >&2
    exit 17
  fi
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]

mkdir -p "$root"
{
  printf 'protocol=qwen38-task-specific-nested-loo-ttt-airv4-bf16-%s-v1\n' "$host_tag"
  printf 'created_at=%s\nquery_labels_used_for_training=false\n' "$(date -Is)"
  printf 'task_ids=%s\ntask_count=4\nquery_count=6\n' "$task_ids"
  printf 'production_container=%s\n' "$production_container"
  sha256sum "$panel" "$plan" "$runner" "$scorer" "$challenges" "$solutions" "$model_marker"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$(date -Is)" >"$root/HANDOFF_READY"
say "stopping only $production_container for the bounded nested-LOO gate"
sudo -n docker stop --time 60 "$production_container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  [[ -n "$busy" ]] || break
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]] || { say "unexpected GPU process after production stop: $busy" >&2; exit 18; }

printf '%s\n' "$(date -Is)" >"$root/STARTED"
set +e
timeout --signal=TERM --kill-after=60 14400 \
  env PYTHONPATH="$bundle" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$runner" \
    --model-path "$model" \
    --challenges "$challenges" \
    --task-ids "$task_ids" \
    --output-dir "$root/generation" \
    --seed 20260830 \
    --max-length 8192 \
    --max-new-tokens 2048 \
    --inference-batch-size 4 \
    --train-batch-size 1 \
    --learning-rate 1e-5 \
    --lora-r 8 \
    --lora-alpha 16 \
    --assistant-prefill '[[' \
    2>&1 | tee "$root/run.log"
runner_status=${PIPESTATUS[0]}
set -e
[[ "$runner_status" == 0 ]]

"$venv/bin/python" "$scorer" \
  --run "$root/generation/run.json" \
  --protocol "$root/generation/protocol.json" \
  --solutions "$solutions" \
  --output "$root/independent_score.json" >"$root/scorer.stdout.log"

python3 - "$root/generation/run.json" "$root/generation/protocol.json" "$root/independent_score.json" <<'PY'
import json
import sys
from pathlib import Path

run, protocol, score = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
if run.get("status") != "complete" or run.get("query_labels_used_for_training") is not False:
    raise SystemExit("generator incomplete or label-safety marker missing")
if protocol.get("solution_file_argument_supported") is not False:
    raise SystemExit("generator solution-file contract failed")
if protocol.get("outer_heldout_demo_used_for_adaptation") is not False:
    raise SystemExit("outer heldout demonstration leaked into adaptation")
if protocol.get("final_refit_occurs_after_budget_selection") is not True:
    raise SystemExit("final refit ordering contract failed")
if set(run.get("arms") or {}) != {"base_airv4", "nested_loo_airv4"}:
    raise SystemExit("arm set mismatch")
if any(run["arms"][name].get("completed_rows") != 24 for name in run["arms"]):
    raise SystemExit("AIRV4 row-count mismatch")
if len(run.get("tasks") or {}) != 4:
    raise SystemExit("task-selection count mismatch")
if any(int(row.get("selected_budget", -1)) not in {0, 1, 3} for row in run["tasks"].values()):
    raise SystemExit("selected update budget outside frozen set")
if score.get("status") != "passed" or score.get("query_labels_used_for_training") is not False:
    raise SystemExit("offline scorer failed")
PY

restore_production
printf 'runner_status=0\nfinal_status=complete\nfinished_at=%s\n' "$(date -Is)" >"$root/status.txt"
printf '%s\n' "$(date -Is)" >"$root/COMPLETE"
say 'nested-LOO TTT/AIRV4 gate complete; production restored for terminal audit'
