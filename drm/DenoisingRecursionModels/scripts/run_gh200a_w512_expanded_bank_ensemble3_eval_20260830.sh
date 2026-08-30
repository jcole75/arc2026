#!/usr/bin/env bash
set -Eeuo pipefail

readonly BUNDLE=/home/ubuntu/arc2026-staged/w512-expanded-bank-ensemble3-v1-20260830
readonly ROOT=/home/ubuntu/arc2026/eval_out/w512_candidate_verifier_expanded_nvfp4_ensemble3_v1_gh200a_20260830
readonly CONTAINER=qwen38-opencode-precommit-fixed-c30
readonly INNER=$BUNDLE/drm/scripts/run_gh200a_w512_candidate_verifier_independent8_eval_20260830.sh
readonly BANK_SHA=93f943f5efc41a596ba5d0efe95519792e092c0248c8e7111771a4a5b9a45ea4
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
[[ -x "$INNER" || -s "$INNER" ]]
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

mkdir -p "$ROOT"
sudo docker inspect "$CONTAINER" >"$ROOT/PRESERVED_VLLM_INSPECT.json"
cp "$BUNDLE/docs/experiments/w512_candidate_verifier_expanded_nvfp4_ensemble3_plan_20260830.json" "$ROOT/plan.json"
sudo docker stop -t 90 "$CONTAINER" >/dev/null
for _ in $(seq 1 90); do
  pgrep -af '[V]LLM::EngineCore' | grep -q . || break
  sleep 1
done
if pgrep -af '[V]LLM::EngineCore' | grep -q .; then
  printf 'vLLM engine did not drain\n' >&2
  exit 3
fi

run_seed() {
  seed=$1
  train_root=$2
  checkpoint_sha=$3
  (cd "$train_root" && sha256sum -c --quiet SHA256SUMS)
  [[ -f "$train_root/TRAINING_COMPLETE" && -f "$train_root/TRAINING_AUDIT_COMPLETE" ]]
  printf '%s  %s\n' "$checkpoint_sha" "$train_root/checkpoints/step_1000" | sha256sum -c --quiet
  say "evaluating expanded bank with seed $seed"
  env \
    VERIFIER_EVAL_BUNDLE="$BUNDLE" \
    VERIFIER_EVAL_ROOT="$ROOT/seed$seed" \
    VERIFIER_TRAIN_ROOT="$train_root" \
    VERIFIER_BANK_SHA="$BANK_SHA" \
    VERIFIER_PANEL_SHA="$PANEL_SHA" \
    VERIFIER_PANEL_KEY=dev_task_ids \
    VERIFIER_CHECKPOINT_STEP=1000 \
    VERIFIER_CHECKPOINT_SHA="$checkpoint_sha" \
    bash "$INNER"
  [[ -f "$ROOT/seed$seed/EVALUATION_AUDIT_COMPLETE" ]]
  (cd "$ROOT/seed$seed" && sha256sum -c --quiet SHA256SUMS)
}

run_seed 42 /home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_gh200a_20260830 \
  91cc75f2feedf714bb68ba3f43124dba41e23d494a25141c2c80ad996fb82d50
run_seed 43 /home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_seed43_step1000_gh200a_20260830 \
  5eb53b4ca5fb764fd9d25092ececff65b155297fdfdd0750736ece340ada4f36
run_seed 44 /home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_seed44_step1000_gh200a_20260830 \
  2363df863ec40a83c3e636e426f2132112a53945a4f2db82c3a2db8896649ea8

restore_vllm
touch "$ROOT/VLLM_RESTORED"
touch "$ROOT/RESULT_COMPLETE"
manifest=$(mktemp /tmp/w512-expanded-bank-ensemble3-manifest.XXXXXX)
(cd "$ROOT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$ROOT/SHA256SUMS"
(cd "$ROOT" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "expanded-bank three-seed label-safe metrics complete at $ROOT"
