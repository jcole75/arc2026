#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-confirm15-r4-b8-20260831}
repo=/home/ubuntu/arc2026
root=${LLADA_ROOT:-$repo/eval_out/architects_llada_confirm15_r4_b8_gh200b_20260831}
plan=$bundle/docs/experiments/architects_llada_confirm15_r4_b8_gh200b_plan_20260831.json
panel=$bundle/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runner=$bundle/scripts/run_architects_llada_holdout.py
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
[[ "$(sha256sum "$model/tokenizer.json" | awk '{print $1}')" == c92a44d341cdfe70ba0a9dc6331b52d0f5e489bd35d89766885aa7927e52fceb ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == 2a986a514e0e759130fbf8539fd2c7768f36c77bb40c4530c3555db9646f567b ]]
python3 - "$plan" "$panel" "$challenges" <<'PY'
import json, sys
from pathlib import Path

plan, panel, challenges = (json.loads(Path(value).read_text()) for value in sys.argv[1:])
task_ids = [str(value) for value in panel["dev_task_ids"]]
if task_ids != plan["panel"]["task_ids"] or len(task_ids) != 15:
    raise SystemExit("confirm15 panel drift")
if sum(len(challenges[task_id]["test"]) for task_id in task_ids) != 25:
    raise SystemExit("confirm15 query-count drift")
if plan["model"]["recursions"] != 4 or plan["model"]["batch_size"] != 8:
    raise SystemExit("selected LLaDA configuration drift")
if plan["model"]["infer_augs"] != 8 or plan["runtime"]["expected_request_count"] != 200:
    raise SystemExit("LLaDA request contract drift")
if plan["label_safety"]["generator_solution_argument_supported"] is not False:
    raise SystemExit("label-safety contract drift")
PY

for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/orchestrate_opencode_experiment_queue\.py' \
  '/scripts/train_qwen' \
  '/scripts/run_architects_llada_holdout\.py' \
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
PYTHONPATH="$runtime_overlay" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import json, huggingface_hub, platform, tokenizers, torch, transformers
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "huggingface_hub": huggingface_hub.__version__, "cuda": torch.version.cuda}, sort_keys=True))
PY

say 'stopping preserved vLLM for the bounded LLaDA confirm15 screen'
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
  timeout --signal=TERM --kill-after=60 1200 \
    env PYTHONPATH="$runtime_overlay:$bundle" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
    --plan "$plan" --challenges "$challenges" --model "$model" --output-dir "$root"
) >"$root/generation.log" 2>&1

"$venv/bin/python" - "$root/run.json" <<'PY'
import json, sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
metrics = run["metrics"]["architects_llada_runner"]
if run["status"] != "complete" or metrics["generation_errors"]:
    raise SystemExit("LLaDA confirm15 is infrastructure-invalid")
if metrics["request_count"] != 200 or metrics["completed_request_count"] != 200:
    raise SystemExit("LLaDA confirm15 request-count mismatch")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
restore_production
production_stopped=0
say 'LLaDA confirm15 complete and production vLLM restored'
