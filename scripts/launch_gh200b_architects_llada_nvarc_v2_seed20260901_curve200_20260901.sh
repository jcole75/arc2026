#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_NVARC_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-nvarc-v2-seed20260901-curve200-20260901}
repo=/home/ubuntu/arc2026
root=${LLADA_NVARC_ROOT:-$repo/eval_out/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901}
plan=$bundle/docs/experiments/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_plan_20260901.json
dataset=$bundle/data/nvarc_v2_allshard_sample.parquet
receipt=$bundle/data/nvarc_v2_allshard_sample_receipt.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runner=$bundle/scripts/run_architects_llada_nvarc_v2_continuation.py
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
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
[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$model/tokenizer.json" | awk '{print $1}')" == c92a44d341cdfe70ba0a9dc6331b52d0f5e489bd35d89766885aa7927e52fceb ]]
[[ "$(sha256sum "$dataset" | awk '{print $1}')" == be268ff4a5a613af694cf7f8da96d0a25649625dbb0893d65f374ac7c0e6f23d ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]

PYTHONPATH="$runtime_overlay:$bundle" "$venv/bin/python" - "$plan" "$receipt" <<'PY'
import importlib.metadata as metadata
import json, sys
from pathlib import Path

plan, receipt = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
if plan["training"]["steps"] != 200 or plan["training"]["evaluation_checkpoints"] != [0, 8, 16, 24, 32, 64, 200]:
    raise SystemExit("LLaDA NVARC-v2 continuation schedule drift")
if plan["training"]["training_pairs_per_step"] != 2:
    raise SystemExit("pairwise continuation contract drift")
if plan["training"]["seed"] != 20260901 or plan["evaluation"]["seed"] != 20260831:
    raise SystemExit("training/evaluation seed contract drift")
if plan["training"]["activation_checkpointing"] != "whole_layer":
    raise SystemExit("activation-checkpointing contract drift")
if plan["evaluation"]["batch_size"] != 8 or plan["evaluation"]["recursions"] != 4:
    raise SystemExit("confirm15 evaluation contract drift")
if receipt["rows"] != 17920 or len(receipt["source_rows"]) != 10:
    raise SystemExit("deterministic NVARC-v2 sample drift")
if any(value <= 0 for value in receipt["source_rows"].values()):
    raise SystemExit("NVARC-v2 source omitted")
if metadata.version("peft") != "0.20.0" or metadata.version("transformers") != "4.57.0":
    raise SystemExit("LLaDA runtime version drift")
PY

# Import the complete frozen runner dependency graph before creating the run
# root or stopping the production server.  The first launch revealed that the
# bundle was missing src.modules; this makes that class of packaging drift a
# fail-closed, zero-GPU preflight.
(cd "$bundle" && PYTHONPATH="$runtime_overlay:$bundle" "$venv/bin/python" - <<'PY'
from scripts.run_architects_llada_nvarc_v2_continuation import main  # noqa: F401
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
cp "$receipt" "$root/dataset_receipt.json"
sudo -n docker inspect "$container" | tee "$root/PRESERVED_VLLM_INSPECT.json" >/dev/null
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$runtime_overlay:$bundle" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as m, json, platform, torch
print(json.dumps({name: m.version(name) for name in ("torch", "transformers", "peft", "accelerate", "safetensors", "pyarrow")} | {"python": platform.python_version(), "cuda": torch.version.cuda}, sort_keys=True))
PY

say 'stopping preserved vLLM for rebuilt-NVARC-v2 LLaDA continuation'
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
  timeout --signal=TERM --kill-after=60 7200 \
    env PYTHONPATH="$runtime_overlay:$bundle" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
    --plan "$plan" --dataset "$dataset" --dataset-receipt "$receipt" \
    --challenges "$challenges" --model "$model" --output-dir "$root"
) >"$root/training.log" 2>&1

"$venv/bin/python" - "$root/run.json" <<'PY'
import json, sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
if run["status"] != "complete" or run["steps"] != 200:
    raise SystemExit("LLaDA NVARC-v2 continuation incomplete")
if run["evaluation_checkpoints"] != [0, 8, 16, 24, 32, 64, 200]:
    raise SystemExit("checkpoint receipt drift")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("label-safety receipt failed")
if run["training_pairs_per_step"] != 2 or run["activation_checkpointing"] != "whole_layer":
    raise SystemExit("training mechanism receipt drift")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
restore_production
production_stopped=0
say 'rebuilt-NVARC-v2 LLaDA continuation complete and production vLLM restored'
