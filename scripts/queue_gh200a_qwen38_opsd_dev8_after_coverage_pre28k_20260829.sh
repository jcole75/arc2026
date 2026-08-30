#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor_root=$repo/eval_out/qwen38_27b_nvfp4_coverage1h_pre28k_xhigh_c8_holdout15_gh200a_20260828
predecessor_state=$predecessor_root/orchestrator.state.json
submission_marker=$repo/eval_out/kaggle_fp8_production_submission_20260829.json
model_root=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
model_marker=$model_root/SNAPSHOT_COMPLETE.json
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
trainer=$repo/scripts/train_qwen35_arc_opsd_lora.py
helper=$repo/scripts/train_qwen35_arc_text_lora.py
run=$repo/eval_out/qwen38_bf16_opsd_dev8_u1_3_10_gh200a_20260829
container=qwen38-opencode-precommit-fixed-c30

trainer_sha=04b8811cc96ceffb9d72d274fd0836be1f52d16a5ba4d2ce496574bd30d18a87
helper_sha=6faf5ae73ab61c6406c116631b05552787844d7f291c009f3f730d1d27a15e56
challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5
solutions_sha=9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9
model_revision=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_server() {
  if sudo -n docker inspect "$container" >/dev/null 2>&1; then
    if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" != true ]]; then
      say "restoring preserved production container $container"
      sudo -n docker start "$container" >/dev/null
    fi
    for _ in $(seq 1 180); do
      if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        say "production vLLM restored"
        return 0
      fi
      sleep 2
    done
    say "ERROR: production vLLM did not become healthy after restore" >&2
    return 1
  fi
}

on_exit() {
  status=$?
  if [[ -d "$run" ]]; then
    if [[ $status -eq 0 ]]; then
      printf '%s\n' "$(date -Is)" >"$run/QUEUE_COMPLETE"
    else
      printf '%s exit_status=%s\n' "$(date -Is)" "$status" >"$run/FAILED"
    fi
  fi
  restore_server || true
  exit "$status"
}
trap on_exit EXIT

cd "$repo"
[[ "$(sha256sum "$trainer" | awk '{print $1}')" == "$trainer_sha" ]]
[[ "$(sha256sum "$helper" | awk '{print $1}')" == "$helper_sha" ]]
[[ "$(sha256sum data/arc-agi-2_training_challenges.json | awk '{print $1}')" == "$challenges_sha" ]]
[[ "$(sha256sum data/arc-agi-2_training_solutions.json | awk '{print $1}')" == "$solutions_sha" ]]
[[ ! -e "$run" ]]

say "waiting for the coverage1h pre28K predecessor to finish naturally"
while :; do
  if [[ -s "$predecessor_state" ]]; then
    if python3 - "$predecessor_state" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
statuses = [row.get("status") for row in state.get("jobs", {}).values()]
raise SystemExit(0 if len(statuses) == 15 and all(value == "complete" for value in statuses) else 1)
PY
    then
      break
    fi
  fi
  sleep 30
done
say "coverage1h pre28K is terminal 15/15"

say "waiting for the verified Kaggle FP8 production submission"
while [[ ! -s "$submission_marker" ]]; do
  sleep 30
done
python3 - "$submission_marker" <<'PY'
import json, sys

marker = json.load(open(sys.argv[1]))
if marker.get("competition") != "arc-prize-2026-arc-agi-2":
    raise SystemExit("Kaggle submission marker competition mismatch")
if not str(marker.get("kernel", "")).startswith("jcole75/opencode-qwen38-fp8-"):
    raise SystemExit("Kaggle submission marker kernel mismatch")
if int(marker.get("version", 0)) != 1 or int(marker.get("submission_ref", 0)) <= 0:
    raise SystemExit("Kaggle submission marker is incomplete")
print(
    "verified Kaggle submission marker: "
    f"kernel={marker['kernel']} version={marker['version']} ref={marker['submission_ref']}"
)
PY

say "waiting for the exact pinned Qwen3.8 BF16 snapshot"
while [[ ! -s "$model_marker" ]]; do
  sleep 30
done
python3 - "$model_marker" "$model_revision" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
if data.get("repo_id") != "Qwen/Qwen3.8-27B" or data.get("revision") != sys.argv[2]:
    raise SystemExit("Qwen3.8 model provenance mismatch")
if int(data.get("file_count", 0)) < 20 or int(data.get("total_bytes", 0)) < 40_000_000_000:
    raise SystemExit("Qwen3.8 snapshot is unexpectedly incomplete")
print(f"model snapshot verified: files={data['file_count']} bytes={data['total_bytes']}")
PY
[[ -s "$model_root/config.json" ]]
[[ -s "$model_root/model.safetensors.index.json" ]]

say "waiting for any bounded inference experiment to drain before the OPSD model swap"
while pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py' \
  | grep -v "$predecessor_root" | grep -v 'pgrep -af' | grep -q .; do
  sleep 30
done

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" == true ]]
if pgrep -af 'orchestrate_opencode_experiment_queue.py' | grep -v "$predecessor_root" | grep -q .; then
  say "ERROR: another OpenCode orchestrator is still active" >&2
  exit 1
fi

mkdir -p "$run"
printf '%s\n' "$(date -Is)" >"$run/QUEUED"
{
  echo "generated_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "model_repo=Qwen/Qwen3.8-27B"
  echo "model_revision=$model_revision"
  echo "objective=on_policy_privileged_topk_forward_distillation"
  echo "selection=task-disjoint public ARC2 dev8"
  echo "checkpoints=1,3,10"
  echo "query_labels_used_for_training=false"
  sha256sum "$trainer" "$helper" data/arc-agi-2_training_challenges.json data/arc-agi-2_training_solutions.json "$model_marker"
} >"$run/PROVENANCE_START.txt"

say "stopping only the preserved inference container before BF16 LoRA training"
sudo -n docker stop --time 60 "$container" >/dev/null
for _ in $(seq 1 60); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  [[ -z "$busy" ]] && break
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]] || { say "ERROR: unexpected GPU process(es): $busy" >&2; exit 1; }

printf '%s\n' "$(date -Is)" >"$run/STARTED"
say "starting exact Qwen3.8 OPSD cumulative step1/3/10 screen on public dev8"
PYTHONPATH=$repo/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$trainer" \
  --model-path "$model_root" \
  --challenges "$repo/data/arc-agi-2_training_challenges.json" \
  --solutions "$repo/data/arc-agi-2_training_solutions.json" \
  --output-dir "$run" \
  --seed 20260829 \
  --split-seed 20260829 \
  --eval-fraction 0.15 \
  --eval-task-limit 8 \
  --train-task-limit 128 \
  --train-views 1 \
  --max-length 8192 \
  --eval-max-new-tokens 2048 \
  --rollout-max-new-tokens 512 \
  --rollout-temperature 0.7 \
  --rollout-top-p 0.95 \
  --teacher-top-k 32 \
  --distill-temperature 1.0 \
  --checkpoints 1,3,10 \
  --learning-rate 1e-5 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0 \
  --max-inference-batch-size 2 \
  --batch-memory-fraction 0.98 \
  --inference-probe-new-tokens 64 \
  2>&1 | tee "$run/run.log"

python3 - "$run/run.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
if data.get("status") != "complete" or data.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD run status or label-separation contract failed")
if len(data.get("dev_task_ids", [])) != 8:
    raise SystemExit("OPSD dev suite is not exactly eight tasks")
if set(data.get("train_task_ids", [])) & set(data.get("dev_task_ids", [])):
    raise SystemExit("OPSD train/dev task overlap")
for step in ("0", "1", "3", "10"):
    row = data.get("evaluations", {}).get(step, {})
    if int(row.get("tasks", 0)) != 8:
        raise SystemExit(f"step {step} does not contain eight evaluated tasks")
print("OPSD terminal audit passed")
PY
find "$run" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$run/SHA256SUMS"
sha256sum -c "$run/SHA256SUMS"
touch "$run/AUDIT_COMPLETE"
say "OPSD screen complete and audited"
