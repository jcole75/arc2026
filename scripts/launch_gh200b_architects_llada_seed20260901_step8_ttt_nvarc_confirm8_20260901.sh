#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-seed20260901-step8-ttt-nvarc-confirm8-20260901}
repo=/home/ubuntu/arc2026
root=${LLADA_ROOT:-$repo/eval_out/architects_llada_seed20260901_step8_ttt_nvarc_confirm8_gh200b_20260901}
runroot=$root/run
plan=$bundle/docs/experiments/architects_llada_seed20260901_step8_ttt_nvarc_confirm8_gh200b_plan_20260901.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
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
[[ "$(sha256sum "$model/modeling_recursive.py" | awk '{print $1}')" == 8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]
[[ "$(sha256sum "$adapter/checkpoint_receipt.json" | awk '{print $1}')" == ba366ae016d1b5a31aa8600ead38c96661af5d0289bce5be83dbddce5302ae99 ]]

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
expected = [
    "78332cb0", "dd6b8c4b", "7666fa5d", "581f7754",
    "53fb4810", "446ef5d2", "332f06d7", "b6f77b65",
]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("step8 TTT confirm8 task panel drift")
if sum(len(challenges[value]["test"]) for value in expected) != 14:
    raise SystemExit("step8 TTT confirm8 query count drift")
if plan["ttt"]["steps"] != 32 or plan["ttt"]["evaluation_checkpoints"] != [0, 5, 16, 32]:
    raise SystemExit("step8 TTT checkpoint drift")
if plan["ttt"]["training_pairs_per_step"] != 2 or plan["inference"]["batch_size"] != 4:
    raise SystemExit("step8 TTT settings drift")
if plan["label_safety"]["test_outputs_used_for_training"] is not False:
    raise SystemExit("step8 TTT label-safety drift")
for name, expected_version in plan["runtime"]["package_versions"].items():
    actual = sys.version.split()[0] if name == "python" else metadata.version(name)
    if actual != expected_version:
        raise SystemExit(f"step8 TTT runtime drift for {name}: {actual} != {expected_version}")
PY

(cd "$bundle" && PYTHONPATH="$pythonpath" "$venv/bin/python" - <<'PY'
from scripts.run_architects_llada_ttt_curve import main  # noqa: F401
from src.modules.architects_llada_runner import _load_model  # noqa: F401
from src.modules.grid_utils import is_grid  # noqa: F401
PY
)

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_holdout\.py' \
  '/scripts/run_architects_llada_ttt_curve\.py' \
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
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$pythonpath" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as m
import json
import platform
import torch

print(json.dumps({name: m.version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors")} | {"python": platform.python_version(), "cuda": torch.version.cuda}, sort_keys=True))
PY

say 'stopping preserved idle vLLM for bounded seed-step8 TTT confirm8'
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

(
  cd "$root"
  timeout --signal=TERM --kill-after=60 5400 \
    env PYTHONPATH="$pythonpath" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
    --plan "$plan" --challenges "$challenges" --model "$model" \
    --initial-adapter "$adapter" --output-dir "$runroot"
) >"$root/training.log" 2>&1

"$venv/bin/python" - "$runroot/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
expected = [
    "78332cb0", "dd6b8c4b", "7666fa5d", "581f7754",
    "53fb4810", "446ef5d2", "332f06d7", "b6f77b65",
]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 14:
    raise SystemExit("step8 TTT confirm8 run contract failed")
if run["ttt_steps"] != 32 or run["checkpoints"] != [0, 5, 16, 32]:
    raise SystemExit("step8 TTT confirm8 checkpoint contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("step8 TTT confirm8 label-safety contract failed")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
date -Is >"$root/PRODUCTION_RESTORED"
touch "$root/COMPLETE"
say 'seed-step8 TTT confirm8 complete and production vLLM restored'
