#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_TTT_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-ttt-l4loo3-b4-20260831}
repo=/home/ubuntu/arc2026
root=${LLADA_TTT_ROOT:-$repo/eval_out/architects_llada_ttt_l4loo3_r4_b4_gh200b_20260831}
plan=$bundle/docs/experiments/architects_llada_ttt_l4loo3_r4_b4_gh200b_plan_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runner=$bundle/scripts/run_architects_llada_ttt_curve.py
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
[[ "$(sha256sum "$model/modeling_recursive.py" | awk '{print $1}')" == 8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]

PYTHONPATH="$runtime_overlay:$bundle" "$venv/bin/python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json, sys
from pathlib import Path

plan, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
task_ids = [str(value) for value in plan["panel"]["task_ids"]]
expected = ["7666fa5d", "78332cb0", "8f215267"]
if task_ids != expected or sum(len(challenges[value]["test"]) for value in task_ids) != 4:
    raise SystemExit("LLaDA TTT L4 leave-one-out panel drift")
ttt = plan["ttt"]
if ttt["steps"] != 128 or ttt["evaluation_checkpoints"] != [0, 16, 128]:
    raise SystemExit("LLaDA TTT curve drift")
if ttt["lora_rank"] != 32 or ttt["batch_size"] != 1:
    raise SystemExit("LLaDA TTT LoRA contract drift")
if ttt.get("training_pairs_per_step") != 2 or ttt.get("activation_checkpointing") != "whole_layer":
    raise SystemExit("LLaDA pairwise LOO/checkpointing contract drift")
if plan["inference"]["recursions"] != 4 or plan["inference"]["batch_size"] != 4:
    raise SystemExit("LLaDA inference contract drift")
if plan["label_safety"]["test_outputs_used_for_training"] is not False:
    raise SystemExit("LLaDA TTT label-safety drift")
if metadata.version("peft") != "0.20.0" or metadata.version("transformers") != "4.57.0":
    raise SystemExit("LLaDA TTT runtime version drift")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_holdout\.py' \
  '/scripts/run_architects_llada_ttt_curve\.py' \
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
sudo -n docker inspect "$container" | tee "$root/PRESERVED_VLLM_INSPECT.json" >/dev/null
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$runtime_overlay:$bundle" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as m, json, platform, torch
print(json.dumps({name: m.version(name) for name in ("torch", "transformers", "peft", "accelerate", "safetensors")} | {"python": platform.python_version(), "cuda": torch.version.cuda}, sort_keys=True))
PY

say 'stopping preserved vLLM for the bounded LLaDA TTT curve'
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
  timeout --signal=TERM --kill-after=60 2400 \
    env PYTHONPATH="$runtime_overlay:$bundle" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
    --plan "$plan" --challenges "$challenges" --model "$model" --output-dir "$root"
) >"$root/training.log" 2>&1

"$venv/bin/python" - "$root/run.json" <<'PY'
import json, sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
expected = [
    "7666fa5d", "78332cb0", "8f215267",
]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 4:
    raise SystemExit("LLaDA TTT run contract failed")
if run["ttt_steps"] != 128 or run["checkpoints"] != [0, 16, 128]:
    raise SystemExit("LLaDA TTT checkpoint contract failed")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("LLaDA TTT label-safety contract failed")
if run.get("training_pairs_per_step") != 2 or run.get("activation_checkpointing") != "whole_layer":
    raise SystemExit("LLaDA pairwise LOO/checkpointing receipt missing")
if not run.get("cuda_peak_allocated_bytes") or not run.get("cuda_peak_reserved_bytes"):
    raise SystemExit("LLaDA TTT memory instrumentation missing")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
restore_production
production_stopped=0
say 'LLaDA TTT curve complete and production vLLM restored'
