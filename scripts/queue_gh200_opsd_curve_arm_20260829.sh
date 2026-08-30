#!/usr/bin/env bash
set -Eeuo pipefail

# Queue one preregistered OPSD learning-curve arm. This fails closed on a
# stale root, an active evaluator, or an unhealthy production endpoint.
usage() {
  echo "usage: $0 HOST_LABEL SEED REMOTE_ROOT PREDECESSOR_ROOT [PREDECESSOR_UNIT]" >&2
  exit 2
}
[[ $# -eq 4 || $# -eq 5 ]] || usage
host_label=$1
seed=$2
remote_root=$3
predecessor_root=$4
predecessor_unit=${5:-}
[[ "$host_label" =~ ^gh200[ab]$ ]] || usage
[[ "$seed" == 20260829 || "$seed" == 20260830 ]] || usage
if [[ "$host_label" == gh200a && "$seed" != 20260829 ]] || \
   [[ "$host_label" == gh200b && "$seed" != 20260830 ]]; then
  echo "seed/host mapping is frozen: gh200a=20260829, gh200b=20260830" >&2
  exit 2
fi
[[ "$remote_root" =~ ^/home/ubuntu/arc2026/eval_out/qwen38_bf16_opsd_curve_seed(20260829|20260830)_dev8_5_15_50_gh200[ab]_20260829$ ]] || usage
expected_root="/home/ubuntu/arc2026/eval_out/qwen38_bf16_opsd_curve_seed${seed}_dev8_5_15_50_${host_label}_20260829"
[[ "$remote_root" == "$expected_root" ]] || usage
[[ "$predecessor_root" == /home/ubuntu/arc2026/eval_out/* ]] || usage

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-curve-20260829
trainer=$bundle/train_qwen35_arc_opsd_lora.py
helper=$bundle/train_qwen35_arc_text_lora.py
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
model_marker=$model/SNAPSHOT_COMPLETE.json
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
if [[ "$host_label" == gh200a ]]; then
  container=qwen38-opencode-precommit-fixed-c30
else
  container=qwen38-nvfp4-opencode-taskgroup-c30
fi
queue_lock=$repo/eval_out/.gh200-opsd-curve-$host_label.lock
checkpoints=5,15,50
tasks=ff72ca3e,12422b43,31adaf00,88207623,dae9d2b5,3428a4f5,9110e3c5,1cf80156

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 9>"$queue_lock"
flock -n 9 || { say "OPSD curve $host_label queue lock held; refusing duplicate" >&2; exit 11; }
[[ -s "$bundle/SHA256SUMS" ]] || { say "missing staged OPSD curve bundle" >&2; exit 12; }
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$trainer" && -f "$helper" && -s "$model_marker" && -s "$challenges" && -s "$solutions" ]]

if [[ -e "$remote_root" ]]; then
  leftovers=$(find "$remote_root" -mindepth 1 -maxdepth 1 \
    ! -name QUEUED ! -name QUEUE_PROVENANCE.txt -print -quit)
  if [[ -n "$leftovers" || ! -s "$remote_root/QUEUED" ]]; then
    say "refusing duplicate or stale OPSD curve root: $remote_root" >&2
    exit 13
  fi
  say "resuming the same fresh queued OPSD curve root"
else
  mkdir -p "$remote_root"
  printf '%s\n' "$(date -Is)" >"$remote_root/QUEUED"
fi
{
  printf 'host_label=%s\nseed=%s\ncheckpoints=%s\n' "$host_label" "$seed" "$checkpoints"
  printf 'predecessor_root=%s\npredecessor_unit=%s\n' "$predecessor_root" "$predecessor_unit"
  printf 'objective=two-seed_opsd_learning_curve_public_dev8\nquery_labels_used_for_training=false\n'
  sha256sum "$trainer" "$helper" "$challenges" "$solutions" "$model_marker"
} >"$remote_root/QUEUE_PROVENANCE.txt"

restore_server() {
  if sudo -n docker inspect "$container" >/dev/null 2>&1; then
    if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" != true ]]; then
      say "restoring preserved production container $container"
      sudo -n docker start "$container" >/dev/null
    fi
    for _ in $(seq 1 180); do
      if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        return 0
      fi
      sleep 2
    done
  fi
  return 1
}

queue_failed() {
  rc=$?
  printf '%s rc=%s\n' "$(date -Is)" "$rc" >"$remote_root/QUEUE_FAILED" 2>/dev/null || true
  restore_server || true
  exit "$rc"
}
trap queue_failed ERR

if [[ -n "$predecessor_unit" ]]; then
  say "waiting for exact predecessor unit $predecessor_unit"
  while systemctl --user is-active --quiet "$predecessor_unit"; do
    sleep 10
  done
fi

say "waiting for exact predecessor evaluator to finish"
while :; do
  pid=''
  if [[ -s "$predecessor_root/evaluator.pid" ]]; then
    pid=$(tr -d '[:space:]' <"$predecessor_root/evaluator.pid")
  fi
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    sleep 10
    continue
  fi
  if [[ -s "$predecessor_root/records.json" ]]; then
    break
  fi
  if [[ -e "$predecessor_root/FAILED" ]]; then
    say "predecessor failed; refusing OPSD model swap" >&2
    exit 14
  fi
  sleep 10
done

# This is a handoff barrier, not a generic idle poll. The same process check
# is repeated immediately before touching the preserved inference container.
say "waiting for every evaluator/trainer process to drain"
while pgrep -af 'run_nvarc_opencode_fallback\.py|orchestrate_opencode_experiment_queue\.py|train_qwen35_arc_opsd_lora\.py|eval_qwen38_opsd_merged_adapter_dev8\.py' \
  | grep -v 'pgrep -af' | grep -q .; do
  sleep 10
done

curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" == qwen38-nvfp4 ]]
[[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" == true ]]

printf '%s\n' "$(date -Is)" >"$remote_root/HANDOFF_READY"
say "stopping only preserved vLLM container for BF16 OPSD curve arm seed=$seed"
sudo -n docker stop --time 60 "$container" >/dev/null
for _ in $(seq 1 90); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  if [[ -z "$busy" ]]; then
    break
  fi
  sleep 2
done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
[[ -z "$busy" ]] || { say "unexpected GPU process(es) after vLLM stop: $busy" >&2; exit 15; }

printf '%s\n' "$(date -Is)" >"$remote_root/STARTED"
printf '%s\n' "$BASHPID" >"$remote_root/queue.pid"
say "starting seed=$seed cumulative OPSD checkpoints=$checkpoints on fixed public dev8"
PYTHONPATH="$bundle" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$venv/bin/python" -u "$trainer" \
  --model-path "$model" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --output-dir "$remote_root" \
  --seed "$seed" \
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
  --checkpoints "$checkpoints" \
  --learning-rate 1e-5 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0 \
  --max-inference-batch-size 2 \
  --batch-memory-fraction 0.98 \
  --inference-probe-new-tokens 64 \
  2>&1 | tee "$remote_root/run.log"

python3 - "$remote_root/run.json" "$remote_root/protocol.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1], encoding="utf-8"))
protocol = json.load(open(sys.argv[2], encoding="utf-8"))
if run.get("status") != "complete":
    raise SystemExit("OPSD curve run is not complete")
if run.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD curve label separation failed")
if protocol.get("checkpoints") != [5, 15, 50]:
    raise SystemExit(f"unexpected checkpoints: {protocol.get('checkpoints')}")
if len(run.get("dev_task_ids", [])) != 8 or set(run.get("train_task_ids", [])) & set(run.get("dev_task_ids", [])):
    raise SystemExit("OPSD curve split integrity failed")
if [row.get("update") for row in run.get("trace", [])] != list(range(1, 51)):
    raise SystemExit("OPSD curve trace does not contain cumulative updates 1..50")
if set(run.get("evaluations", {})) != {"0", "5", "15", "50"}:
    raise SystemExit(f"OPSD curve evaluations incomplete: {run.get('evaluations', {}).keys()}")
for step, result in run["evaluations"].items():
    if int(result.get("tasks", 0)) != 8 or int(result.get("rows", 0)) != 11:
        raise SystemExit(f"OPSD curve step {step} panel mismatch")
print("OPSD curve remote integrity gate passed")
PY
find "$remote_root" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$remote_root/SHA256SUMS"
(cd "$remote_root" && sha256sum -c --quiet SHA256SUMS)
restore_server
touch "$remote_root/AUDIT_COMPLETE"
printf '%s\n' "$(date -Is)" >"$remote_root/QUEUE_COMPLETE"
say "OPSD curve arm seed=$seed finished and production vLLM restored"
