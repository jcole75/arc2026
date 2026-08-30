#!/usr/bin/env bash
set -Eeuo pipefail

# Run one fresh-base OPSD rollout-cap arm on GH200B. The two allowed caps are
# intentionally separate roots and separate processes: cap256 waits for the
# audited cap128 root, then loads the base model and creates a new optimizer.
# This script is remote-side and stops/restores only the named production
# container after a fail-closed handoff check.

usage() {
  echo "usage: $0 CAP ROOT [PREDECESSOR_SERVICE PREDECESSOR_ROOT]" >&2
  exit 2
}
[[ $# -eq 2 || $# -eq 4 ]] || usage
cap=$1
root=$2
predecessor_service=${3:-}
predecessor_root=${4:-}
[[ "$cap" == 128 || "$cap" == 256 ]] || usage
if [[ "$cap" == 128 && $# -ne 2 ]] || [[ "$cap" == 256 && $# -ne 4 ]]; then
  usage
fi

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-cap-sweep-20260830
plan=$bundle/docs/experiments/qwen38_opsd_rollout_cap_sweep_b_20260830.json
trainer=$bundle/train_qwen35_arc_opsd_lora.py
helper=$bundle/train_qwen35_arc_text_lora.py
auditor=$repo/scripts/audit_qwen38_opsd_dev8.py
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
model_marker=$model/SNAPSHOT_COMPLETE.json
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
production_container=qwen38-nvfp4-opencode-taskgroup-c30
expected_plan_sha=c2e62226020ea44a94d1504550779a7f5c18cea6f04adbfb74503a8f1b0e998b
expected_trainer_sha=3b655a74dbbaab7120da10f86187ffcf92148cef8288eeab51da0b1fef006efb
expected_helper_sha=6faf5ae73ab61c6406c116631b05552787844d7f291c009f3f730d1d27a15e56
expected_auditor_sha=989e0168195ffd7d7b130a8e2650f10fb4412a7c6b1b6bdb1896d508760ccf48
expected_challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5
expected_solutions_sha=9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9
expected_model_marker_sha=4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962
expected_dev='ff72ca3e,12422b43,31adaf00,88207623,dae9d2b5,3428a4f5,9110e3c5,1cf80156'
expected_service="arc-gh200b-qwen38-opsd-rollout-cap${cap}-20260830.service"

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
production_was_running=0
production_stopped=0

restore_production() {
  [[ "$production_was_running" == 1 ]] || return 0
  sudo -n docker inspect "$production_container" >/dev/null 2>&1 || return 1
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" != true ]]; then
    say "restoring preserved production container $production_container"
    sudo -n docker start "$production_container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local model_id
      model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
      if [[ "$model_id" == qwen38-nvfp4 ]]; then
        production_stopped=0
        say 'production vLLM restored and model identity verified'
        return 0
      fi
    fi
    sleep 2
  done
  say 'production vLLM rollback did not become healthy' >&2
  return 1
}

on_exit() {
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    if [[ -n "$root" && -d "$root" ]]; then
      printf 'cap=%s\nservice=%s\nfailed_at=%s\nrc=%s\n' \
        "$cap" "$expected_service" "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
    fi
    if [[ "$production_stopped" == 1 ]]; then
      restore_production || true
    fi
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ "$root" == "$repo/eval_out/qwen38_bf16_opsd_rollout_cap${cap}_seed20260830_dev8_1_3_5_gh200b_20260830" ]]
if [[ "$cap" == 128 ]]; then
  [[ -z "$predecessor_service" && -z "$predecessor_root" ]]
else
  [[ "$predecessor_service" == arc-gh200b-qwen38-opsd-rollout-cap128-20260830.service ]]
  [[ "$predecessor_root" == "$repo/eval_out/qwen38_bf16_opsd_rollout_cap128_seed20260830_dev8_1_3_5_gh200b_20260830" ]]
fi
[[ -s "$plan" && "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ -s "$trainer" && "$(sha256sum "$trainer" | awk '{print $1}')" == "$expected_trainer_sha" ]]
[[ -s "$helper" && "$(sha256sum "$helper" | awk '{print $1}')" == "$expected_helper_sha" ]]
[[ -s "$auditor" && "$(sha256sum "$auditor" | awk '{print $1}')" == "$expected_auditor_sha" ]]
[[ -s "$challenges" && "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ -s "$solutions" && "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ -s "$model_marker" && "$(sha256sum "$model_marker" | awk '{print $1}')" == "$expected_model_marker_sha" ]]
[[ ! -e "$root" ]]
mkdir -p "$root"
printf '%s\n' "$(date -Is)" >"$root/QUEUED"

if [[ "$cap" == 256 ]]; then
  say "waiting for exact predecessor $predecessor_service to finish"
  while systemctl --user is-active --quiet "$predecessor_service"; do
    sleep 10
  done
  while :; do
    if [[ -e "$predecessor_root/FAILED" || -e "$predecessor_root/QUEUE_FAILED" ]]; then
      say "cap128 predecessor failed; refusing cap256 arm" >&2
      exit 14
    fi
    if [[ -e "$predecessor_root/AUDIT_COMPLETE" && -e "$predecessor_root/QUEUE_COMPLETE" ]]; then
      break
    fi
    sleep 10
  done
  (cd "$predecessor_root" && sha256sum -c --quiet SHA256SUMS)
fi

assert_no_known_work() {
  for pattern in \
    '/train_qwen35_arc_opsd_lora\\.py' \
    '/run_nvarc_opencode_fallback\\.py' \
    '/orchestrate_opencode_experiment_queue\\.py' \
    '/eval_qwen38_opsd_merged_adapter_dev8\\.py'; do
    if pgrep -af "$pattern" | grep -v 'pgrep -af' | grep -q .; then
      say "known evaluator/trainer process is active ($pattern)" >&2
      return 1
    fi
  done
}

assert_production() {
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  local model_id
  model_id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  [[ "$model_id" == qwen38-nvfp4 ]]
  [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]
}

assert_no_known_work
assert_production
production_was_running=1
{
  printf 'protocol=qwen38-opsd-rollout-cap-sweep-b1\n'
  printf 'service=%s\ncap=%s\nseed=20260830\nsplit_seed=20260829\n' "$expected_service" "$cap"
  printf 'root=%s\npredecessor_service=%s\npredecessor_root=%s\n' "$root" "$predecessor_service" "$predecessor_root"
  printf 'checkpoints=1,3,5\nrollout_max_new_tokens=%s\n' "$cap"
  printf 'fresh_model_from_base=true\nfresh_optimizer_from_base=true\nprior_adapter_loaded=false\n'
  printf 'query_labels_used_for_training=false\ndev_task_ids=%s\n' "$expected_dev"
  printf 'production_container=%s\nproduction_endpoint=http://127.0.0.1:8000\n' "$production_container"
  printf 'plan_sha256=%s\n' "$expected_plan_sha"
  sha256sum "$plan" "$trainer" "$helper" "$auditor" "$challenges" "$solutions" "$model_marker"
} >"$root/PROVENANCE_START.txt"
printf '%s\n' "$(date -Is)" >"$root/HANDOFF_READY"
say "stopping only preserved production vLLM at exact cap${cap} handoff"
sudo -n docker stop --time 60 "$production_container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
    sed '/^[[:space:]]*$/d' || true)
  if [[ -z "$busy" ]]; then
    break
  fi
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
  sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]] || { say "unexpected GPU process after production stop: $busy" >&2; exit 15; }
printf '%s\n' "$(date -Is)" >"$root/STARTED"
printf '%s\n' "$BASHPID" >"$root/queue.pid"
say "starting fresh-base OPSD cap${cap} seed20260830 checkpoints=1,3,5"
PYTHONPATH="$bundle" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$trainer" \
  --model-path "$model" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --output-dir "$root" \
  --seed 20260830 \
  --split-seed 20260829 \
  --eval-fraction 0.15 \
  --eval-task-limit 8 \
  --train-task-limit 128 \
  --train-views 1 \
  --max-length 8192 \
  --eval-max-new-tokens 2048 \
  --rollout-max-new-tokens "$cap" \
  --rollout-temperature 0.7 \
  --rollout-top-p 0.95 \
  --teacher-top-k 32 \
  --distill-temperature 1.0 \
  --checkpoints 1,3,5 \
  --learning-rate 1e-5 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0 \
  --max-inference-batch-size 2 \
  --batch-memory-fraction 0.98 \
  --inference-probe-new-tokens 64 \
  2>&1 | tee "$root/run.log"

python3 - "$root/run.json" "$root/protocol.json" "$cap" "$expected_dev" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
protocol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
cap = int(sys.argv[3])
expected_dev = sys.argv[4].split(",")
if run.get("status") != "complete" or run.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD cap arm is incomplete or not label-safe")
if run.get("dev_task_ids") != expected_dev or set(run.get("train_task_ids", [])) & set(expected_dev):
    raise SystemExit("OPSD train/dev split integrity failed")
if protocol.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD protocol is not label-safe")
args = protocol.get("args") or {}
if int(args.get("seed", -1)) != 20260830 or int(args.get("split_seed", -1)) != 20260829:
    raise SystemExit("OPSD seed mismatch")
if int(args.get("rollout_max_new_tokens", -1)) != cap:
    raise SystemExit("rollout cap mismatch")
if [int(value) for value in protocol.get("checkpoints", [])] != [1, 3, 5]:
    raise SystemExit("checkpoint mismatch")
if [int(row.get("update", -1)) for row in run.get("trace", [])] != [1, 2, 3, 4, 5]:
    raise SystemExit("trace is not exactly cumulative updates 1..5")
if set(run.get("evaluations", {})) != {"0", "1", "3", "5"}:
    raise SystemExit("evaluation checkpoints incomplete")
for value in run["evaluations"].values():
    if int(value.get("tasks", 0)) != 8 or int(value.get("rows", 0)) != 11:
        raise SystemExit("evaluation panel mismatch")
print(f"OPSD cap{cap} remote integrity gate passed")
PY

python3 "$auditor" --run "$root/run.json" --protocol "$root/protocol.json" \
  --output "$root/independent_audit.json"
python3 - "$root/independent_audit.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if report.get("status") != "passed" or report.get("dev_query_count") != 11:
    raise SystemExit("independent OPSD audit failed")
if sorted(int(value) for value in report.get("evaluations", {}) if value != "0") != [1, 3, 5]:
    raise SystemExit("independent audit checkpoints mismatch")
print("independent OPSD cap audit passed")
PY

assert_no_known_work
restore_production
find "$root" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE ! -name QUEUE_COMPLETE ! -name FAILED \
  -print0 | sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
touch "$root/AUDIT_COMPLETE"
printf '%s\n' "$(date -Is)" >"$root/QUEUE_COMPLETE"
say "cap${cap} OPSD arm complete, audited, and production vLLM restored"
