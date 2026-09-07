#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-arc15-hard51-60-dev10-settings-b2-retry1-20260901}
repo=/home/ubuntu/arc2026
root=${LLADA_ROOT:-$repo/eval_out/architects_llada_arc15_hard51_60_dev10_settings_b2_gh200b_retry1_20260901}
plan=$bundle/docs/experiments/architects_llada_arc15_hard51_80_dev10_settings_plan_20260901.json
challenges=$bundle/data/arc15-hard51-80-challenges.json
orchestrator=$bundle/scripts/run_architects_llada_settings_grid.py
child_runner=$bundle/scripts/run_architects_llada_ttt_curve.py
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/checkpoint-000008
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
bnb_overlay=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
pythonpath=$bnb_overlay:$runtime_overlay:$bundle
container=qwen38-nvfp4-opencode-taskgroup-c30
container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

production_stopped=0
restore_production() {
  [[ "$production_stopped" == 1 ]] || return 0
  if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" != true ]]; then
    sudo -n docker start "$container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      production_stopped=0
      date -Is >"$root/PRODUCTION_RESTORED"
      say 'production vLLM restored'
      return 0
    fi
    sleep 2
  done
  return 1
}

on_exit() {
  rc=$?
  restore_production || true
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
[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum /home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/wheels/bitsandbytes-0.48.1-py3-none-manylinux_2_24_aarch64.whl | awk '{print $1}')" == b7f440aee5ec8cb1d028b0d3b2d71e97c302766dc605232293f4a0f7e48b5c75 ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 0d5f81a0b5655d507533f50762268c21a322d5468f1a81059eec24cc61691563 ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]
[[ "$(sha256sum "$adapter/checkpoint_receipt.json" | awk '{print $1}')" == ba366ae016d1b5a31aa8600ead38c96661af5d0289bce5be83dbddce5302ae99 ]]

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = [f"task_{value}" for value in range(51, 81)]
if plan["panel"]["task_ids"] != expected or list(challenges) != expected:
    raise SystemExit("ARC-1.5 hard30 panel drift")
if plan["panel"]["dev_task_ids"] != expected[:10] or plan["panel"]["confirm_task_ids"] != expected[10:]:
    raise SystemExit("dev/confirmation split drift")
if sum(len(challenges[key]["test"]) for key in expected) != 30:
    raise SystemExit("ARC-1.5 hard30 query drift")
if any(set(row) != {"input"} for task in challenges.values() for row in task["test"]):
    raise SystemExit("challenge file contains test output")
if len(plan["arms"]) != 5 or [arm["name"] for arm in plan["arms"]] != [
    "zero_r2_a4_b2", "zero_r4_a4_b2", "zero_r4_a8_b2", "zero_r8_a8_b2", "ttt16_r4_a8_b2"
]:
    raise SystemExit("settings-grid arm drift")
if any(int(arm["batch_size"]) != 2 for arm in plan["arms"]):
    raise SystemExit("L4 batch-size contract drift")
if plan["label_safety"]["test_outputs_used_for_training"] is not False:
    raise SystemExit("label-safety drift")
for name, expected_version in plan["runtime"]["package_versions"].items():
    actual = sys.version.split()[0] if name == "python" else metadata.version(name)
    if actual != expected_version:
        raise SystemExit(f"runtime drift for {name}: {actual} != {expected_version}")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_holdout\.py' \
  '/scripts/run_architects_llada_ttt_curve\.py' \
  '/scripts/run_architects_llada_settings_grid\.py' \
  '/scripts/run_architects_llada_nvarc_v2_continuation\.py' \
  '/scripts/run_codet5'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because another evaluator or trainer is active: $pattern" >&2
    exit 17
  fi
done
[[ "$(sudo -n docker inspect "$container" --format '{{.Id}} {{.State.Running}}')" == "$container_id true" ]]
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_running\{.*\} 0(\.0)?$'
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_waiting\{.*\} 0(\.0)?$'

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
date -Is >"$root/STARTED"
cp "$plan" "$root/plan.json"
# The launcher runs as ubuntu; sudo is required only for docker socket access,
# while the receipt must remain owned by the experiment account.
# shellcheck disable=SC2024
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"

say 'stopping preserved idle vLLM for bounded ARC-1.5 Hard dev10 settings screen'
sudo -n docker stop -t 90 "$container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
  sleep 1
done
if pgrep -af '[V]LLM::EngineCore' | grep -q .; then
  say 'vLLM engine did not drain after container stop' >&2
  exit 19
fi

timeout --signal=TERM --kill-after=60 3600 \
  env PYTHONPATH="$pythonpath" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$orchestrator" \
  --plan "$plan" --challenges "$challenges" --model "$model" \
  --initial-adapter "$adapter" --child-runner "$child_runner" --output-dir "$root/grid" \
  >"$root/grid.log" 2>&1

"$venv/bin/python" - "$root/grid/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
if run["status"] != "complete" or len(run["arms"]) != 5 or run["query_count"] != 10:
    raise SystemExit("settings-grid run contract failed")
if run["test_outputs_used_for_training"] is not False or run["test_outputs_used_for_generation"] is not False:
    raise SystemExit("settings-grid label-safety contract failed")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
touch "$root/COMPLETE"
say 'ARC-1.5 Hard dev10 settings screen complete and production vLLM restored'
