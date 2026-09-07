#!/usr/bin/env bash
set -Eeuo pipefail

readonly BUNDLE=/home/ubuntu/arc2026-staged/w512-cap24-group-gate-20260830
readonly ROOT=/home/ubuntu/arc2026/eval_out/w512_candidate_verifier_cap24_group_gate_gh200a_20260830
readonly CONTAINER=qwen38-opencode-precommit-fixed-c30
readonly INNER=$BUNDLE/drm/scripts/run_gh200a_w512_candidate_verifier_independent8_eval_20260830.sh
readonly TRAIN_ROOT=/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_seed43_step1000_gh200a_20260830
readonly CHECKPOINT_SHA=5eb53b4ca5fb764fd9d25092ececff65b155297fdfdd0750736ece340ada4f36
readonly BANK_SHA=837d0d6d698b10eb2ca9c7463c82ee544a7c5a839dd27fe2cff825152de56685
readonly PANEL_SHA=f67a6c9928cb136cfd739c21215de40fac8533b2d0a79fdca88c1fdb2583e704
completed=false

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_vllm() {
  sudo docker start "$CONTAINER" >/dev/null 2>&1 || true
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
      [[ "$model" == qwen38-nvfp4 ]] && return 0
    fi
    sleep 10
  done
  return 1
}

on_exit() {
  rc=$?
  set +e
  restore_vllm
  if [[ "$completed" != true && -d "$ROOT" ]]; then
    printf 'exit_code=%s timestamp=%s\n' "$rc" "$(date -Is)" >"$ROOT/FAILED"
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$ROOT" ]]
cd "$BUNDLE"
sha256sum -c --quiet SHA256SUMS
[[ -s "$INNER" ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[e]valuate_candidate_input_verifier.py|[p]retrain.py' | grep -q .; then
  printf 'another evaluator is active\n' >&2
  exit 2
fi
[[ "$(sudo docker inspect -f '{{.State.Running}}' "$CONTAINER")" == true ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
engine_pid=$(pgrep -f '[V]LLM::EngineCore')
[[ -n "$engine_pid" ]]
while read -r gpu_pid; do
  [[ -z "$gpu_pid" || "$gpu_pid" == "$engine_pid" ]]
done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)

(cd "$TRAIN_ROOT" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$TRAIN_ROOT/TRAINING_COMPLETE" && -f "$TRAIN_ROOT/TRAINING_AUDIT_COMPLETE" ]]
printf '%s  %s\n' "$CHECKPOINT_SHA" "$TRAIN_ROOT/checkpoints/step_1000" | sha256sum -c --quiet

mkdir -p "$ROOT"
sudo docker inspect "$CONTAINER" >"$ROOT/PRESERVED_VLLM_INSPECT.json"
cp "$BUNDLE/docs/experiments/w512_candidate_verifier_cap24_group_gate_plan_20260830.json" "$ROOT/plan.json"
sudo docker stop -t 90 "$CONTAINER" >/dev/null
for _ in $(seq 1 90); do
  pgrep -af '[V]LLM::EngineCore' | grep -q . || break
  sleep 1
done
if pgrep -af '[V]LLM::EngineCore' | grep -q .; then
  printf 'vLLM engine did not drain\n' >&2
  exit 3
fi

say 'ranking capped-24K candidate bank with frozen seed-43 W512 verifier'
env \
  VERIFIER_EVAL_BUNDLE="$BUNDLE" \
  VERIFIER_EVAL_ROOT="$ROOT/seed43" \
  VERIFIER_TRAIN_ROOT="$TRAIN_ROOT" \
  VERIFIER_BANK_SHA="$BANK_SHA" \
  VERIFIER_PANEL_SHA="$PANEL_SHA" \
  VERIFIER_PANEL_KEY=dev_task_ids \
  VERIFIER_CHECKPOINT_STEP=1000 \
  VERIFIER_CHECKPOINT_SHA="$CHECKPOINT_SHA" \
  bash "$INNER"
[[ -f "$ROOT/seed43/EVALUATION_AUDIT_COMPLETE" ]]
(cd "$ROOT/seed43" && sha256sum -c --quiet SHA256SUMS)

restore_vllm
touch "$ROOT/VLLM_RESTORED"
touch "$ROOT/RESULT_COMPLETE"
manifest=$(mktemp /tmp/w512-cap24-group-gate-manifest.XXXXXX)
(cd "$ROOT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$ROOT/SHA256SUMS"
(cd "$ROOT" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "capped-24K W512 label-safe ranking complete at $ROOT"
