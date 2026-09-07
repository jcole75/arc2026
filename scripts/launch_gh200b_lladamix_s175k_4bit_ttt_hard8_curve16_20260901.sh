#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADAMIX_TTT_BUNDLE:-/home/ubuntu/arc2026-staged/lladamix-s175k-4bit-ttt-hard8-curve16-20260901}
repo=/home/ubuntu/arc2026
root=${LLADAMIX_TTT_ROOT:-$repo/eval_out/architects_lladamix_s175k_4bit_ttt_hard8_curve16_gh200b_20260901}
runroot=$root/run
plan=$bundle/docs/experiments/architects_lladamix_s175k_4bit_ttt_hard8_curve16_gh200b_plan_20260901.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runner=$bundle/scripts/run_architects_llada_ttt_curve.py
model=/home/ubuntu/arc2026/models/.kagglehub-cache/models/dfranzen/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit/Transformers/default/1
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
transformers_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
bnb_overlay=/home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/site-packages
pythonpath=$bnb_overlay:$transformers_overlay:$bundle
container=qwen38-nvfp4-opencode-taskgroup-c30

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
[[ "$(sha256sum "$transformers_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$transformers_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum /home/ubuntu/arc2026-runtime/bitsandbytes-0.48.1/wheels/bitsandbytes-0.48.1-py3-none-manylinux_2_24_aarch64.whl | awk '{print $1}')" == b7f440aee5ec8cb1d028b0d3b2d71e97c302766dc605232293f4a0f7e48b5c75 ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 3602814004 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 682c68f03ca5710877b27009a22bd239dc009eea81f47a6d76d118398d16053e ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 96669d8cd683766dbed459c4a4c4c392bb4577244949a3c4d9d4ec1298bda96e ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]

PYTHONPATH="$pythonpath" "$venv/bin/python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
task_ids = [str(value) for value in plan["panel"]["task_ids"]]
if len(task_ids) != 8 or sum(len(challenges[value]["test"]) for value in task_ids) != 13:
    raise SystemExit("hard8 panel drift")
if plan["ttt"]["steps"] != 16 or plan["ttt"]["evaluation_checkpoints"] != [0, 5, 16]:
    raise SystemExit("TTT curve schedule drift")
if plan["ttt"]["lora_rank"] != 8 or plan["ttt"]["training_pairs_per_step"] != 2:
    raise SystemExit("TTT QLoRA contract drift")
if plan["inference"]["recursions"] != 4 or plan["inference"]["batch_size"] != 8:
    raise SystemExit("recursive inference contract drift")
for name, expected in plan["runtime"]["package_versions"].items():
    actual = sys.version.split()[0] if name == "python" else metadata.version(name)
    if actual != expected:
        raise SystemExit(f"runtime drift for {name}: {actual} != {expected}")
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
[[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" == true ]]
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
date -Is >"$root/STARTED"
cp "$plan" "$root/plan.json"
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$pythonpath" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as metadata
import json
import platform
import torch

names = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors")
payload = {name: metadata.version(name) for name in names}
payload.update({"python": platform.python_version(), "cuda": torch.version.cuda})
print(json.dumps(payload, sort_keys=True))
PY

say 'stopping preserved vLLM for bounded public-4bit LLaDA TTT curve'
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

timeout --signal=TERM --kill-after=60 2700 \
  env PYTHONPATH="$pythonpath" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
  --plan "$plan" --challenges "$challenges" --model "$model" --output-dir "$runroot" \
  >"$root/training.log" 2>&1

"$venv/bin/python" - "$runroot/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
if run["status"] != "complete" or run["ttt_steps"] != 16:
    raise SystemExit("public-4bit LLaDA TTT run incomplete")
if run["checkpoints"] != [0, 5, 16] or len(run["task_ids"]) != 8:
    raise SystemExit("checkpoint or task receipt drift")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("label-safety receipt failed")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
restore_production
production_stopped=0
say 'public-4bit LLaDA TTT curve complete and production vLLM restored'
