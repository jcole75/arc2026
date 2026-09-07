#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-step8-ttt16-global20264831-full30-20260901}
repo=/home/ubuntu/arc2026
root=${LLADA_ROOT:-$repo/eval_out/architects_llada_seed20260901_step8_ttt16_global20264831_full30_gh200b_20260901}
runroot=$root/run
plan=$bundle/docs/experiments/architects_llada_seed20260901_step8_ttt16_global20264831_full30_gh200b_plan_20260901.json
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
    "16b78196", "16de56c4", "221dfab4", "247ef758", "2d0172a1",
    "332f06d7", "36a08778", "3dc255db", "409aa875", "446ef5d2",
    "4a21e3da", "4c416de3", "53fb4810", "581f7754", "62593bfd",
    "7666fa5d", "78332cb0", "7b0280bc", "7b3084d4", "88bcf3b4",
    "8f215267", "9385bd28", "9bbf930d", "abc82100", "b6f77b65",
    "c7f57c3e", "d35bdbdc", "dd6b8c4b", "e12f9a14", "f560132c",
]
if plan["panel"]["task_ids"] != expected or len(expected) != 30:
    raise SystemExit("full30 task panel drift")
if sum(len(challenges[value]["test"]) for value in expected) != 50:
    raise SystemExit("full30 query-count drift")
if plan["ttt"]["steps"] != 16 or plan["ttt"]["evaluation_checkpoints"] != [0, 5, 16]:
    raise SystemExit("TTT checkpoint drift")
if plan["ttt"]["seed"] != 20264831 or plan["inference"]["seed_scope"] != "global_fixed_v1":
    raise SystemExit("global-fixed seed contract drift")
if plan["ttt"]["training_pairs_per_step"] != 2 or plan["inference"]["batch_size"] != 4:
    raise SystemExit("TTT settings drift")
if plan["label_safety"]["test_outputs_used_for_training"] is not False:
    raise SystemExit("label-safety drift")
for name, expected_version in plan["runtime"]["package_versions"].items():
    actual = sys.version.split()[0] if name == "python" else metadata.version(name)
    if actual != expected_version:
        raise SystemExit(f"runtime drift for {name}: {actual} != {expected_version}")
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

say 'stopping preserved idle vLLM for bounded full30 TTT16 gate'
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
import math
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
if run["status"] != "complete" or len(run["task_ids"]) != 30 or run["query_count"] != 50:
    raise SystemExit("full30 TTT run contract failed")
if run["ttt_steps"] != 16 or run["checkpoints"] != [0, 5, 16]:
    raise SystemExit("TTT checkpoint contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("label-safety contract failed")
rows = [row for task in run["task_reports"] for row in task["training"]]
if len(rows) != 30 * 16 or not all(math.isfinite(float(row["loss"])) for row in rows):
    raise SystemExit("training-metric contract failed")
if int(run["cuda_peak_reserved_bytes"]) > 24696061952:
    raise SystemExit("L4-memory contract failed")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
restore_production
production_stopped=0
date -Is >"$root/PRODUCTION_RESTORED"
touch "$root/COMPLETE"
say 'full30 TTT16 gate complete and production vLLM restored'
