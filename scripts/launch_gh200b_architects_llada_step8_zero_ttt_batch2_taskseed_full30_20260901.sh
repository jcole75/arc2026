#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-step8-zero-ttt-batch2-taskseed-full30-20260901}
plan=${LLADA_PLAN:-$bundle/docs/experiments/architects_llada_seed20260901_step8_zero_ttt_batch2_taskseed_full30_gh200b_plan_20260901.json}
runner=$bundle/scripts/run_architects_llada_ttt_curve.py
root=${LLADA_ROOT:-/home/ubuntu/arc2026/eval_out/architects_llada_seed20260901_step8_zero_ttt_batch2_taskseed_full30_gh200b_20260901}
runroot=$root/run
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
adapter=/home/ubuntu/arc2026/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/checkpoint-000008
challenges=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
bnb_overlay=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
pythonpath=$bnb_overlay:$runtime_overlay:$bundle
container=qwen38-nvfp4-opencode-taskgroup-c30
container_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
production_stopped=0
expected_plan_sha=${LLADA_PLAN_SHA:-301ffe3a2a11e4a886c37fd68923122cdf945408d866abc37140acc65848812e}
expected_runner_sha=${LLADA_RUNNER_SHA:-a10d2b5793d0c24122ae347e16cb762fb11eddf9898300f8bf749845bdd38fd3}
expected_seed_scope=${LLADA_SEED_SCOPE:-task_id_sha256_v1}
expected_seed=${LLADA_SEED:-20260831}

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_production() {
  if [[ "$production_stopped" == 1 ]]; then
    sudo -n docker start "$container" >/dev/null || true
    for _ in $(seq 1 180); do
      if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        date -Is >"$root/PRODUCTION_RESTORED"
        return 0
      fi
      sleep 2
    done
    return 1
  fi
}
fail() {
  rc=$?
  trap - ERR INT TERM
  if [[ -d "$root" ]]; then
    printf '%s\n' "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  restore_production || true
  exit "$rc"
}
trap fail ERR INT TERM

[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]

"$venv/bin/python" - "$plan" "$challenges" "$expected_seed_scope" "$expected_seed" <<'PY'
import json, sys
from pathlib import Path
plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:3])
expected_seed_scope, expected_seed = sys.argv[3], int(sys.argv[4])
expected = list(challenges)
assert plan["panel"]["task_ids"] == expected and len(expected) == 30
assert sum(len(challenges[value]["test"]) for value in expected) == 50
assert plan["ttt"]["steps"] == 0 and plan["ttt"]["evaluation_checkpoints"] == [0]
assert plan["inference"]["batch_size"] == 2
assert plan["inference"]["seed_scope"] == expected_seed_scope
assert plan["ttt"]["seed"] == expected_seed
assert plan["label_safety"]["test_outputs_used_for_training"] is False
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_ttt_curve\.py' \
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
say 'stopping preserved idle vLLM for task-seeded zero-TTT batch2 full30'
sudo -n docker stop -t 90 "$container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
  sleep 1
done
! pgrep -af '[V]LLM::EngineCore' | grep -q .

(
  cd "$root"
  timeout --signal=TERM --kill-after=60 2400 \
    env PYTHONPATH="$pythonpath" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
    --plan "$plan" --challenges "$challenges" --model "$model" \
    --initial-adapter "$adapter" --output-dir "$runroot"
) >"$root/run.log" 2>&1

"$venv/bin/python" - "$runroot/run.json" <<'PY'
import json, sys
from pathlib import Path
run = json.loads(Path(sys.argv[1]).read_text())
expected = list(json.loads(Path("/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json").read_text()))
assert run["status"] == "complete" and run["task_ids"] == expected and run["query_count"] == 50
assert run["ttt_steps"] == 0 and run["checkpoints"] == [0]
assert run["query_labels_used_for_training"] is False
assert all(len({cp["seed"] for cp in row["checkpoints"]}) == 1 for row in run["task_reports"])
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
touch "$root/COMPLETE"
say 'task-seeded zero-TTT batch2 full30 complete and production restored'
