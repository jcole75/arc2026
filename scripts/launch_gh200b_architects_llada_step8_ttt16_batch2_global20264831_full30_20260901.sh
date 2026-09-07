#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:?set LLADA_BUNDLE}
plan=$bundle/plan.json
runner=$bundle/scripts/run_architects_llada_ttt_curve.py
repo=/home/ubuntu/arc2026
run_id=architects_llada_step8_ttt16_batch2_global20264831_full30_gh200b_20260901
root=$repo/eval_out/$run_id
runroot=$root/run
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/checkpoint-000008
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
bnb_overlay=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
pythonpath=$bnb_overlay:$runtime_overlay:$bundle
container=qwen38-nvfp4-opencode-taskgroup-c30
container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_plan_sha=${LLADA_PLAN_SHA:?set LLADA_PLAN_SHA}
production_stopped=0

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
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
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 4f88226bb5e9e0ee7a18769c46f78043c54ee855ea88ac77b0d91bbf94b802e3 ]]
[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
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
expected = list(challenges)
if plan["run_id"] != "architects_llada_step8_ttt16_batch2_global20264831_full30_gh200b_20260901":
    raise SystemExit("run identity drift")
if plan["panel"]["task_ids"] != expected or len(expected) != 30:
    raise SystemExit("full30 task panel drift")
if sum(len(challenges[value]["test"]) for value in expected) != 50:
    raise SystemExit("full30 query-count drift")
if any(set(row) != {"input"} for value in expected for row in challenges[value]["test"]):
    raise SystemExit("challenge file exposes test labels")
if plan["ttt"]["steps"] != 16 or plan["ttt"]["evaluation_checkpoints"] != [0, 16]:
    raise SystemExit("TTT16 contract drift")
if plan["ttt"]["seed"] != 20264831 or plan["inference"]["seed_scope"] != "global_fixed_v1":
    raise SystemExit("seed contract drift")
if plan["inference"]["batch_size"] != 2:
    raise SystemExit("batch-size contract drift")
if plan["label_safety"]["test_outputs_used_for_training"] is not False:
    raise SystemExit("label-safety drift")
if hashlib.sha256(challenges_path.read_bytes()).hexdigest() != plan["panel"]["challenge_sha256"]:
    raise SystemExit("challenge identity drift")
if hashlib.sha256(runner_path.read_bytes()).hexdigest() != plan["runtime"]["runner_sha256"]:
    raise SystemExit("runner identity drift")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_ttt_curve\.py' \
  '/scripts/run_architects_llada_settings_grid\.py' \
  '/scripts/run_architects_llada_nvarc_v2_continuation\.py' \
  '/scripts/run_codet5'; do
  if pgrep -af "$pattern" >/dev/null; then
    say "refusing launch because evaluator or trainer is active: $pattern" >&2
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
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
say 'stopping preserved idle vLLM for frozen full30 LLaDA TTT16 deployment gate'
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
  --initial-adapter "$adapter" --output-dir "$runroot" \
  >"$root/run.log" 2>&1

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$runroot/run.json" "$plan" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
plan = json.loads(Path(sys.argv[2]).read_text())
expected = plan["panel"]["task_ids"]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 50:
    raise SystemExit("full30 run contract failed")
if run["ttt_steps"] != 16 or run["checkpoints"] != [0, 16]:
    raise SystemExit("full30 checkpoint contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("label-safety contract failed")
if int(run["cuda_peak_reserved_bytes"]) > int(plan["promotion"]["requires_cuda_reserved_bytes_at_most"]):
    raise SystemExit("L4 memory gate failed")
for step in (0, 16):
    if not (Path(sys.argv[1]).parent / f"submission_step_{step}.json").is_file():
        raise SystemExit(f"missing checkpoint submission {step}")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
touch "$root/COMPLETE"
say 'full30 LLaDA TTT16 deployment gate complete and production vLLM restored'
