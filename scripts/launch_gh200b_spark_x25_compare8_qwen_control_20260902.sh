#!/usr/bin/env bash
set -Eeuo pipefail

base=/home/ubuntu/arc2026-staged/qwen38-opencode-shortest120-timing-20260901
occ=/home/ubuntu/arc2026-staged/qwen38-opencode-arc15-occurrence2-confirm8-20260901
bundle=/home/ubuntu/arc2026-staged/spark-x25-compare8-qwen-control-20260902
root=/lambda/nfs/east-3/arc2026-drm/runs/spark_x25_opencode_residual_compare8_qwen_control_gh200b_20260902
plan=$bundle/spark_x25_4b_opencode_residual_compare8_qwen_control_plan_20260902.json
panel=$occ/docs/experiments/qwen38_opencode_arc15_occurrence2_confirm8_panel_20260901.json
challenges=$occ/data/arc-agi-1-5_eval_set_100_hard_challenges.json
baseline=$occ/prepared/empty_baseline.json
runner=$base/scripts/run_nvarc_opencode_fallback.py
service=arc-gh200b-spark-x25-compare8-qwen-control-20260902.service
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
expected_plan_sha=5123b80b899f140018dcf055b47fde72737c0ea2620027f1e70a3c6b2c623fa2

sha() { sha256sum "$1" | awk '{print $1}'; }
atomic_receipt() {
  local target=$1
  shift
  printf '%s\n' "$@" >"$target.pending"
  mv "$target.pending" "$target"
}
on_exit() {
  local rc=$?
  trap - EXIT INT TERM HUP
  if [[ -d "$root" && $rc -ne 0 ]]; then
    atomic_receipt "$root/FAILED" "utc=$(date -u +%FT%TZ)" "rc=$rc"
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
[[ "$(sha "$plan")" == "$expected_plan_sha" ]]
(cd "$base" && sha256sum -c --quiet SHA256SUMS)
(cd "$occ" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha "$panel")" == dfe5c94a794618f24f46526c2203f53ab4fe637c5e57a13f5d7706f952a16266 ]]
[[ "$(sha "$challenges")" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha "$baseline")" == c569faf8fd497f2f770b71578dbc7a8f440c7048885fce2c99ee1e77165389d0 ]]
[[ "$(sha "$runner")" == 05c087c7f20c6fbbeb0f8b12524f3ee6a5635a28d2735dfb285d4cf83deca733 ]]
[[ "$(sudo docker inspect --format '{{.Id}}' "$production")" == "$production_id" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$production")" == true ]]
[[ "$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(",".join(sorted(x["id"] for x in json.load(sys.stdin)["data"])))')" == qwen38-nvfp4 ]]
for _ in 1 2; do
  metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
  running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/{sum+=$NF} END {print sum+0}')
  waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting\{/{sum+=$NF} END {print sum+0}')
  [[ "$running" == 0 && "$waiting" == 0 ]]
  sleep 2
done
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service" ]]

mkdir -p "$root"
cp "$plan" "$root/plan.json"
cp "$panel" "$root/panel.json"
cp "$bundle/STAGE_SHA256SUMS" "$root/"
sudo docker inspect "$production" | tee "$root/production_container.inspect.json" >/dev/null
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/GPU_BEFORE.csv"
atomic_receipt "$root/STARTED" \
  "utc=$(date -u +%FT%TZ)" \
  "model=qwen38-nvfp4" \
  "tasks=8" \
  "queries=8" \
  "solutions_sent_to_model=false"

started=$(date +%s.%N)
set +e
timeout --signal=TERM --kill-after=60 3000 \
  env PYTHONPATH="$base" python3 -u "$runner" \
    --challenges "$challenges" \
    --nvarc-submission "$baseline" \
    --output "$root/submission.json" \
    --records-output "$root/records.json" \
    --scratch-root "$root/scratch" \
    --base-url http://127.0.0.1:8000 \
    --model-id qwen38-nvfp4 \
    --opencode-variant xhigh \
    --progressive-repair-opencode-variant xhigh \
    --context-size 65536 \
    --output-limit 32768 \
    --stage-timeout 1200 \
    --max-unmodified-solver-steps 6 \
    --detailed-training-feedback \
    --no-write-rescue-timeout 600 \
    --no-write-rescue-variant xhigh \
    --no-write-rescue-max-steps 8 \
    --precommit-timeout 1 \
    --recovery-timeout 1 \
    --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 \
    --reconcile-timeout 900 \
    --precommit-reasoning-budget 8192 \
    --precommit-output-limit 1 \
    --direct-output-limit 8192 \
    --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 \
    --airv-mode single \
    --structured-synthesis-prompt \
    --single-code-only \
    --code-only-phase2-prompt \
    --job-order visible-sjf \
    --concurrency 8 \
    --deadline-seconds 2880 \
    --final-buffer-seconds 60 \
    --allowed-task-ids task_81,task_82,task_83,task_84,task_85,task_93,task_97,task_100 \
    --prompt-only-test-inputs \
    --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap \
    --opencode-sandbox \
    --sandbox-network-mode isolated \
    >"$root/run.log" 2>&1
rc=$?
set -e
ended=$(date +%s.%N)
printf '%s\n' "$rc" >"$root/RUNNER_EXIT_CODE"
python3 - "$root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(json.dumps({
    "started_unix": float(sys.argv[2]),
    "ended_unix": float(sys.argv[3]),
    "wall_seconds": float(sys.argv[3]) - float(sys.argv[2]),
}, indent=2, sort_keys=True) + "\n")
PY
[[ "$rc" == 0 ]]
[[ -s "$root/records.json" && -s "$root/submission.json" ]]
cp --reflink=auto "$root/records.json" "$root/final.records.json"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader >"$root/GPU_AFTER.csv"
atomic_receipt "$root/GENERATION_COMPLETE" \
  "utc=$(date -u +%FT%TZ)" \
  "status=complete" \
  "tasks=8" \
  "solutions_sent_to_model=false"
find "$root" -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 -r sha256sum >"$root/SHA256SUMS"
trap - EXIT INT TERM HUP
