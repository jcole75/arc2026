#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor_unit=${OPSD_PREDECESSOR_UNIT:-arc-gh200a-codeonly-phase2-stepcap40-code32k-after-holdout15b-20260829.service}
predecessor_root=${OPSD_PREDECESSOR_ROOT:-$repo/eval_out/qwen38_27b_nvfp4_codeonly_phase2_stepcap40_code32k_holdout15_c8_gh200a_20260829}
stage=$repo-staged/qwen38-opsd-merged-dev8-20260829
runner=$stage/eval_qwen38_opsd_merged_adapter_dev8.py
helper=$repo/scripts/train_qwen35_arc_text_lora.py
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
source_run=$repo/eval_out/qwen38_bf16_opsd_dev8_u1_3_10_gh200a_20260829
adapter=$source_run/step_1
output=$repo/eval_out/qwen38_bf16_opsd_step1_merged_dev8_gh200a_20260829
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
container=qwen38-opencode-precommit-fixed-c30

runner_sha=07fc06cc4cf5b673fdba44d9fee0431822b9a1e3792dd6fc4f9545c185e45769
helper_sha=6faf5ae73ab61c6406c116631b05552787844d7f291c009f3f730d1d27a15e56
adapter_sha=b2e88ede776505365c746c37f09024bdf02525efb288fe43356d107dacfbcf5d
adapter_config_sha=d1b75ffeea2a44098063cb4e8e5deaaac6f5b1063dd9261ae3fba996b34b65e4
protocol_sha=17be0ddb5dd188c511dfa0a70e6f36ab61346e2330fa99e31fb30b57a3702f49
reference_sha=b7177722664427146b5fe35c226eec00a923d89d243751929f9fca182af057ea
challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5
solutions_sha=9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_server() {
  if sudo -n docker inspect "$container" >/dev/null 2>&1; then
    if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" != true ]]; then
      say "restoring preserved production container"
      sudo -n docker start "$container" >/dev/null
    fi
    for _ in $(seq 1 180); do
      curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 && return 0
      sleep 2
    done
  fi
  return 1
}

on_exit() {
  status=$?
  if [[ -d "$output" ]]; then
    if [[ $status -eq 0 ]]; then
      printf '%s\n' "$(date -Is)" >"$output/QUEUE_COMPLETE"
    else
      printf '%s exit_status=%s\n' "$(date -Is)" "$status" >"$output/FAILED"
    fi
  fi
  restore_server || true
  exit "$status"
}
trap on_exit EXIT

say "waiting for the frozen cap-40 arm to finish naturally"
while systemctl is-active --quiet "$predecessor_unit"; do sleep 30; done
say "waiting for the cap-40 finalizer to publish its terminal marker"
for _ in $(seq 1 180); do
  [[ -s "$predecessor_root/COMPLETE" ]] && break
  sleep 5
done
[[ -s "$predecessor_root/COMPLETE" ]] || {
  say "cap-40 predecessor did not finish cleanly" >&2
  exit 1
}

cd "$repo"
[[ ! -e "$output" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$runner_sha" ]]
[[ "$(sha256sum "$helper" | awk '{print $1}')" == "$helper_sha" ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == "$adapter_sha" ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == "$adapter_config_sha" ]]
[[ "$(sha256sum "$source_run/protocol.json" | awk '{print $1}')" == "$protocol_sha" ]]
[[ "$(sha256sum "$adapter/dev8.json" | awk '{print $1}')" == "$reference_sha" ]]
[[ "$(sha256sum data/arc-agi-2_training_challenges.json | awk '{print $1}')" == "$challenges_sha" ]]
[[ "$(sha256sum data/arc-agi-2_training_solutions.json | awk '{print $1}')" == "$solutions_sha" ]]
[[ -s "$model/SNAPSHOT_COMPLETE.json" ]]

if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py|eval_qwen38_opsd_merged_adapter_dev8.py' \
  | grep -v "$0" | grep -v 'pgrep -af' | grep -q .; then
  say "another ARC GPU workload is active" >&2
  exit 1
fi
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" == true ]]

mkdir "$output"
printf '%s\n' "$(date -Is)" >"$output/QUEUED"
{
  echo "generated_at=$(date -Is)"
  echo "objective=opsd_step1_merged_adapter_throughput_confirmation"
  echo "panel=public_task_disjoint_dev8_11_queries"
  echo "query_labels_used_for_training=false"
  sha256sum "$runner" "$helper" "$adapter/adapter_model.safetensors" \
    "$adapter/adapter_config.json" "$source_run/protocol.json" "$adapter/dev8.json"
} >"$output/PROVENANCE_START.txt"

say "stopping only the preserved vLLM container for fused BF16 evaluation"
sudo -n docker stop --time 60 "$container" >/dev/null
for _ in $(seq 1 60); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  [[ -z "$busy" ]] && break
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]]

printf '%s\n' "$(date -Is)" >"$output/STARTED"
PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$runner" \
  --model-path "$model" \
  --adapter-path "$adapter" \
  --challenges "$repo/data/arc-agi-2_training_challenges.json" \
  --solutions "$repo/data/arc-agi-2_training_solutions.json" \
  --protocol "$source_run/protocol.json" \
  --reference-evaluation "$adapter/dev8.json" \
  --output-dir "$output/result" \
  --max-length 8192 \
  --eval-max-new-tokens 2048 \
  --max-inference-batch-size 2 \
  --batch-memory-fraction 0.98 \
  --inference-probe-new-tokens 64 \
  2>&1 | tee "$output/run.log"

python3 - "$output/result/run.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
evaluation = run.get("merged_evaluation", {})
if run.get("status") != "complete" or run.get("adapter_merged") is not True:
    raise SystemExit("merged OPSD evaluation did not complete")
if run.get("query_labels_used_for_training") is not False:
    raise SystemExit("label-safe training assertion missing")
if run.get("development_labels_in_model_prompt") is not False:
    raise SystemExit("development-label prompt assertion missing")
if int(evaluation.get("tasks", 0)) != 8 or int(evaluation.get("rows", 0)) != 11:
    raise SystemExit("merged evaluation panel mismatch")
print("merged OPSD terminal integrity gate passed")
PY
find "$output" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c SHA256SUMS >/dev/null)
touch "$output/AUDIT_COMPLETE"
say "merged OPSD step-1 dev8 confirmation complete"
