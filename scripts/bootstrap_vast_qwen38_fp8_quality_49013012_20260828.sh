#!/usr/bin/env bash
set -euo pipefail

instance_id=49013012
expected_label=arc-qwen38-fp8-tp2-20260828a
remote_host=root@185.101.222.16
remote_port=17358
remote_key=/home/jcole75/.ssh/vast_ai_ed25519
repo=/home/jcole75/arc2026
remote_repo=/workspace/arc2026
plan=vast_qwen38_fp8_mtp1_codeonly_low_promptonly_16k_c8_holdout15_plan_20260829.json
run_root=/workspace/eval_out/qwen38_fp8_mtp1_codeonly_low_promptonly_16k_c8_holdout15_vast49013012_20260828
server_log=/workspace/eval_out/qwen38_fp8_mtp1_16k_c8_vast49013012_server.log
server_pid=/workspace/eval_out/qwen38_fp8_mtp1_16k_c8_vast49013012_server.pid

ssh_args=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=12
  -i "$remote_key"
  -p "$remote_port"
  "$remote_host"
)
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"

python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" \
  --expected-label "$expected_label" \
  --env-file "$repo/.env" \
  --dry-run

ssh "${ssh_args[@]}" \
  'mkdir -p /workspace/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test /workspace/arc2026/eval_out /workspace/eval_out /home/jcole75/.opencode/bin'
rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' \
  -e "$rsync_shell" "$repo/scripts/" "$remote_host:$remote_repo/scripts/"
rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' \
  -e "$rsync_shell" "$repo/src/" "$remote_host:$remote_repo/src/"
rsync -a -e "$rsync_shell" \
  "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/" \
  "$remote_host:$remote_repo/dist/kaggle-datasets/arc2-holdout30-drm-test/"
rsync -a -e "$rsync_shell" \
  "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" \
  "$repo/eval_out/$plan" \
  "$remote_host:$remote_repo/eval_out/"
rsync -a -e "$rsync_shell" \
  /home/jcole75/.opencode/bin/opencode \
  "$remote_host:/home/jcole75/.opencode/bin/opencode"

ssh "${ssh_args[@]}" bash -s -- \
  "$remote_repo" "$plan" "$run_root" "$server_log" "$server_pid" <<'REMOTE'
set -euo pipefail
repo=$1
plan=$2
run_root=$3
server_log=$4
server_pid=$5

export DEBIAN_FRONTEND=noninteractive
if ! command -v bwrap >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq bubblewrap
fi
if ! /usr/bin/python3 -c 'import scipy' >/dev/null 2>&1; then
  /usr/bin/python3 -m pip install --no-cache-dir 'scipy>=1.14,<1.16'
fi

mkdir -p /home/jcole75 "$repo/.venv/bin" /workspace/eval_out
if [[ ! -e /home/jcole75/arc2026 ]]; then
  ln -s "$repo" /home/jcole75/arc2026
fi
ln -sfn /usr/bin/python3 "$repo/.venv/bin/python"
chmod 0755 /home/jcole75/.opencode/bin/opencode

cd "$repo"
sha256sum "eval_out/$plan" scripts/run_nvarc_opencode_fallback.py \
  scripts/eval_opencode_precommit_reconcile_arc2.py \
  scripts/orchestrate_opencode_experiment_queue.py \
  src/modules/opencode_arc_runner.py \
  src/modules/nvarc_opencode_ensemble.py \
  > /workspace/eval_out/vast49013012_runtime_sources.sha256

if pgrep -af 'vllm serve Qwen/Qwen3.8-27B-FP8' >/dev/null; then
  echo 'refusing to launch a duplicate FP8 server' >&2
  exit 20
fi

nohup setsid "$repo/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_16k_c8.sh" \
  >"$server_log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$server_pid"

for _ in $(seq 1 600); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$(cat "$server_pid")" 2>/dev/null; then
    tail -n 200 "$server_log" >&2 || true
    exit 21
  fi
  sleep 3
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models \
  > /workspace/eval_out/vast49013012_models.json

mkdir -p "$run_root"
nohup setsid /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "eval_out/$plan" \
  --output-root "$run_root" \
  --state "$run_root/orchestrator.state.json" \
  --pid-file "$run_root/orchestrator.pid" \
  --poll-seconds 2 \
  >"$run_root/orchestrator.log" 2>&1 </dev/null &

sleep 2
pid=$(cat "$run_root/orchestrator.pid")
kill -0 "$pid"
printf 'server_pid=%s evaluator_pid=%s run_root=%s\n' \
  "$(cat "$server_pid")" "$pid" "$run_root"
REMOTE
