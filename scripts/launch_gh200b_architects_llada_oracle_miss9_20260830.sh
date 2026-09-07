#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/architects-llada-oracle-miss9-20260830
repo=/home/ubuntu/arc2026
root=$repo/eval_out/architects_llada_oracle_miss9_gh200b_20260830
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
plan=$bundle/docs/experiments/architects_llada_oracle_miss9_gh200b_plan_20260830.json
runner=$bundle/scripts/run_architects_llada_holdout.py
scorer=$bundle/scripts/score_architects_llada_holdout.py
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
model_sha=1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0
model_bytes=13960604928
config_sha=5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4
modeling_recursive_sha=8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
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
  local rc=$?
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
[[ "$(stat -c %s "$model/model.safetensors")" == "$model_bytes" ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == "$model_sha" ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == "$config_sha" ]]
[[ "$(sha256sum "$model/modeling_recursive.py" | awk '{print $1}')" == "$modeling_recursive_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_architects_llada_holdout.py' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 17
fi

mkdir -p "$root"
cp "$plan" "$root/plan.json"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
say 'stopping preserved vLLM so LLaDA can own the GPU'
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
sudo docker stop -t 90 "$container"
production_stopped=1
for _ in $(seq 1 90); do
  if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
  sleep 1
done
! pgrep -af '[V]LLM::EngineCore' | grep -q .

PYTHONPATH="$bundle" "$venv/bin/python" -u "$runner" \
  --plan "$plan" --challenges "$challenges" --model "$model" --output-dir "$root"
touch "$root/COMPLETE"
restore_production
production_stopped=0
