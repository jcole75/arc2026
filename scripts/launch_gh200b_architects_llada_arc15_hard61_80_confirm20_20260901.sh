#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_CONFIRM_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-arc15-hard61-80-confirm20-selected-20260901}
repo=/home/ubuntu/arc2026
plan=$bundle/plan.json
challenges=${LLADA_CONFIRM_CHALLENGES:-$bundle/data/arc15-hard51-80-challenges.json}
runner=$bundle/scripts/run_architects_llada_ttt_curve.py
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/checkpoint-000008
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
bnb_overlay=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
pythonpath=$bnb_overlay:$runtime_overlay:$bundle
container=qwen38-nvfp4-opencode-taskgroup-c30
container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
run_id=$(PYTHONPATH="$pythonpath" "$venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$plan")
[[ "$run_id" =~ ^architects_llada_arc15_hard(61_80|81_100)_confirm20_[a-zA-Z0-9_]+_step(0|5|16)_gh200b_20260901$ ]]
root=$repo/eval_out/$run_id
[[ ! -e "$root" ]]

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

[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum /home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/wheels/bitsandbytes-0.48.1-py3-none-manylinux_2_24_aarch64.whl | awk '{print $1}')" == b7f440aee5ec8cb1d028b0d3b2d71e97c302766dc605232293f4a0f7e48b5c75 ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]
[[ "$(sha256sum "$adapter/checkpoint_receipt.json" | awk '{print $1}')" == ba366ae016d1b5a31aa8600ead38c96661af5d0289bce5be83dbddce5302ae99 ]]

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$plan" "$challenges" "$runner" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

plan_path, challenges_path, runner_path = map(Path, sys.argv[1:])
plan = json.loads(plan_path.read_text())
challenges = json.loads(challenges_path.read_text())
expected = plan["panel"]["task_ids"]
allowed = [
    [f"task_{value}" for value in range(61, 81)],
    [f"task_{value}" for value in range(81, 101)],
]
if expected not in allowed or plan["panel"]["task_count"] != 20:
    raise SystemExit("confirm20 task panel drift")
if hashlib.sha256(challenges_path.read_bytes()).hexdigest() != plan["panel"]["challenge_sha256"]:
    raise SystemExit("confirm20 challenge identity drift")
if plan["panel"]["query_count"] != 20 or sum(len(challenges[key]["test"]) for key in expected) != 20:
    raise SystemExit("confirm20 query-count drift")
if any(set(row) != {"input"} for key in expected for row in challenges[key]["test"]):
    raise SystemExit("challenge file exposes test labels")
if plan["inference"]["batch_size"] != 2:
    raise SystemExit("L4 batch-size contract drift")
step = int(plan["ttt"]["steps"])
expected_checkpoints = [0] if step == 0 else [0, step]
if step not in {0, 5, 16} or plan["ttt"]["evaluation_checkpoints"] != expected_checkpoints:
    raise SystemExit("selected TTT checkpoint drift")
if plan["selection_provenance"]["confirmation_labels_may_not_change_policy"] is not True:
    raise SystemExit("confirmation policy-freeze contract missing")
if plan["promotion"]["confirmation_must_not_reselect_settings"] is not True:
    raise SystemExit("confirmation promotion contract missing")
if plan["label_safety"]["test_outputs_used_for_generation"] is not False:
    raise SystemExit("label-safety drift")
digest = hashlib.sha256(runner_path.read_bytes()).hexdigest()
if digest != plan["runtime"]["runner_sha256"]:
    raise SystemExit("runner identity drift")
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
# shellcheck disable=SC2024
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"

say 'stopping preserved idle vLLM for frozen ARC-1.5 Hard confirm20'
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
  env PYTHONPATH="$pythonpath" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
  --plan "$plan" --challenges "$challenges" --model "$model" \
  --initial-adapter "$adapter" --output-dir "$root/run" \
  >"$root/run.log" 2>&1

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$root/run/run.json" "$plan" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
plan = json.loads(Path(sys.argv[2]).read_text())
expected = plan["panel"]["task_ids"]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 20:
    raise SystemExit("confirm20 run contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("confirm20 label-safety contract failed")
if int(run["cuda_peak_reserved_bytes"]) > int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]):
    raise SystemExit("confirm20 L4 memory gate failed")
step = int(plan["ttt"]["steps"])
if not (Path(sys.argv[1]).parent / f"submission_step_{step}.json").is_file():
    raise SystemExit("selected confirm20 submission missing")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
touch "$root/COMPLETE"
say 'frozen ARC-1.5 Hard confirm20 complete and production vLLM restored'
