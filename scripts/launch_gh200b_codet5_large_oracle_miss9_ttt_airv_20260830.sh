#!/usr/bin/env bash
set -Eeuo pipefail

bundle=/home/ubuntu/arc2026-staged/codet5-large-oracle-miss9-ttt-airv-20260830
repo=/home/ubuntu/arc2026
root=$repo/eval_out/codet5_large_oracle_miss9_ttt_airv_gh200b_20260830
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
plan=$bundle/docs/experiments/codet5_large_oracle_miss9_ttt_airv_gh200b_plan_20260830.json
runner=$bundle/scripts/run_codet5_large_holdout_ttt.py
model=/lambda/nfs/east-3/arc2026-drm/models/codet5_large_20260815
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
production_stopped=0
restore_production() {
  [[ "$production_stopped" == 1 ]] || return 0
  sudo -n docker start "$container" >/dev/null 2>&1 || true
  production_stopped=0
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
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$model/pytorch_model.bin" && -s "$model/config.json" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[r]un_codet5_large_holdout_ttt.py|[r]un_architects_llada_holdout.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 17
fi

mkdir -p "$root"
cp "$plan" "$root/plan.json"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
say 'stopping preserved vLLM so CodeT5-large TTT+AIRV can own the GPU'
sudo docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
sudo docker stop -t 30 "$container" || true
production_stopped=1
for _ in $(seq 1 90); do
  if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
  sleep 1
done

PYTHONPATH="$bundle" "$venv/bin/python" -u "$runner" \
  --plan "$plan" --challenges "$challenges" --model "$model" \
  --output-dir "$root" --ttt-items 42000 --airv-items 20000 --grad-accum 16
touch "$root/COMPLETE"
restore_production
production_stopped=0
