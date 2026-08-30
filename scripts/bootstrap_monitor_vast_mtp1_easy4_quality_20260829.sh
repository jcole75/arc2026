#!/usr/bin/env bash
set -Eeuo pipefail

instance_id=${VAST_INSTANCE_ID:?VAST_INSTANCE_ID is required}
expected_label=${VAST_EXPECTED_LABEL:?VAST_EXPECTED_LABEL is required}
remote_host=${VAST_REMOTE_HOST:?VAST_REMOTE_HOST is required}
remote_port=${VAST_REMOTE_PORT:?VAST_REMOTE_PORT is required}
remote_key=${VAST_REMOTE_KEY:-/home/jcole75/.ssh/vast_ai_ed25519}
repo=/home/jcole75/arc2026
remote_repo=/workspace/arc2026
remote_root=${VAST_REMOTE_ROOT:?VAST_REMOTE_ROOT is required}
archive=${VAST_ARCHIVE:?VAST_ARCHIVE is required}
bootstrap_log=${VAST_BOOTSTRAP_LOG:-$archive/bootstrap.log}
task_ids=332f06d7,8f215267,53fb4810,7666fa5d

mkdir -p "$archive"
exec > >(tee -a "$bootstrap_log") 2>&1

timestamp() { date -Is; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }

ssh_args=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=12
  -i "$remote_key"
  -p "$remote_port"
  "$remote_host"
)
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"

rsync_retry() {
  local attempt
  for attempt in $(seq 1 5); do
    if rsync -a --partial --inplace -e "$rsync_shell" "$@"; then
      return 0
    fi
    say "rsync attempt $attempt failed; retrying resumably"
    sleep 5
  done
  return 1
}

destroy_instance() {
  set +e
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" \
    --expected-label "$expected_label" \
    --env-file "$repo/.env"
  set -e
}

sync_archive() {
  set +e
  rsync -a --partial -e "$rsync_shell" \
    "$remote_host:$remote_root/" "$archive/"
  set -e
}

on_error() {
  local rc=$?
  trap - ERR TERM INT
  say "MTP easy4 bootstrap failed rc=$rc; archiving and destroying exact rental"
  sync_archive
  destroy_instance
  exit "$rc"
}
trap on_error ERR TERM INT

/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" \
  --expected-label "$expected_label" \
  --env-file "$repo/.env" \
  --dry-run

say "waiting for SSH on the exact label-checked rental"
for _ in $(seq 1 180); do
  if ssh "${ssh_args[@]}" true >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
ssh "${ssh_args[@]}" true
ssh "${ssh_args[@]}" \
  'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; df -h /workspace'

ssh "${ssh_args[@]}" \
  "mkdir -p '$remote_repo/scripts' '$remote_repo/src/modules' '$remote_repo/dist/kaggle-datasets/arc2-holdout30-drm-test' '$remote_repo/eval_out' '$remote_root' /home/jcole75/.opencode/bin"
for file in \
  install_vast_vllm_dflash2_pinned.sh \
  launch_vast_qwen38_fp8_tp2_nocustomar_mtp1_arc_16k_c8.sh \
  arc_eval_parse.py \
  run_nvarc_opencode_fallback.py \
  eval_opencode_precommit_reconcile_arc2.py
do
  rsync_retry \
    "$repo/scripts/$file" "$remote_host:$remote_repo/scripts/$file"
done
for file in arc_tools.py opencode_arc_runner.py nvarc_opencode_ensemble.py; do
  rsync_retry \
    "$repo/src/modules/$file" "$remote_host:$remote_repo/src/modules/$file"
done
rsync_retry \
  "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  "$remote_host:$remote_repo/dist/kaggle-datasets/arc2-holdout30-drm-test/"
rsync_retry \
  "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" \
  "$remote_host:$remote_repo/eval_out/"
rsync_retry \
  /home/jcole75/.opencode/bin/opencode \
  "$remote_host:/home/jcole75/.opencode/bin/opencode"

say "starting detached MTP K=1 16K/c8 low-reasoning easy4 quality gate"
ssh "${ssh_args[@]}" bash -s -- "$remote_repo" "$remote_root" "$task_ids" <<'REMOTE'
set -Eeuo pipefail
repo=$1
root=$2
task_ids=$3
host_python=/opt/conda/bin/python3
[[ -x "$host_python" ]] || host_python=/usr/bin/python3
mkdir -p "$root" /home/jcole75 "$repo/.venv/bin" /home/jcole75/.opencode/bin
[[ -e /home/jcole75/arc2026 ]] || ln -s "$repo" /home/jcole75/arc2026
ln -sfn "$host_python" "$repo/.venv/bin/python"
chmod 0755 /home/jcole75/.opencode/bin/opencode

cat >"$root/run.sh" <<'RUNNER'
#!/usr/bin/env bash
set -Eeuo pipefail
repo=/workspace/arc2026
root=${VAST_REMOTE_ROOT:?VAST_REMOTE_ROOT must be set}
task_ids=${VAST_TASK_IDS:?VAST_TASK_IDS must be set}
host_python=/opt/conda/bin/python3
[[ -x "$host_python" ]] || host_python=/usr/bin/python3
exec > >(tee -a "$root/run.log") 2>&1

timestamp() { date -u +%FT%TZ; }
say() { printf '[%s] %s\n' "$(timestamp)" "$*"; }
server_pid=""

stop_server() {
  [[ -n "$server_pid" && -r "/proc/$server_pid/stat" ]] || return 0
  kill -TERM "$server_pid" 2>/dev/null || true
  for _ in $(seq 1 180); do
    [[ -r "/proc/$server_pid/stat" ]] || { server_pid=""; return 0; }
    sleep 1
  done
  return 1
}

finish() {
  local rc=$?
  trap - EXIT
  stop_server || true
  printf '%s\n' "$rc" >"$root/TERMINAL.rc"
  (
    cd "$root"
    find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | \
      xargs -0 sha256sum >SHA256SUMS
  )
  exit "$rc"
}
trap finish EXIT

export DEBIAN_FRONTEND=noninteractive
if ! command -v bwrap >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq bubblewrap
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
ensure_python_deps() {
  # The first three easy4 attempts exposed two different image/bootstrap
  # failures before ARC quality was measured: one image lacked the copied
  # arc_eval_parse.py module, and another reported a successful uv resolve but
  # still could not import numpy from the interpreter used by the evaluator.
  # Install into the exact interpreter that will run the evaluator, then prove
  # imports using that interpreter before downloading the model.
  if "$host_python" -c 'import numpy, scipy' >/dev/null 2>&1; then
    return 0
  fi
  say "installing evaluator dependencies into $host_python"
  uv pip install --python "$host_python" --break-system-packages --reinstall \
    --no-cache 'numpy>=1.26,<3' 'scipy>=1.14,<1.16'
  "$host_python" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)'
}
ensure_python_deps

# Fail before the expensive model download and warmup if the self-contained
# evaluator bundle is missing a transitive local import.
PYTHONPATH="$repo:$repo/scripts" "$host_python" -c \
  'import run_nvarc_opencode_fallback' \
  >"$root/evaluator_import_preflight.log" 2>&1

say "installing exact pinned vLLM build"
bash "$repo/scripts/install_vast_vllm_dflash2_pinned.sh" \
  >"$root/install.log" 2>&1
export PATH="/workspace/vllm-dflash2-a9a17e709/bin:$PATH"

say "launching MTP K=1 TP2 server at 16K/c8"
GPU_MEMORY_UTILIZATION=0.90 \
MAX_MODEL_LEN=16384 \
MAX_NUM_SEQS=8 \
MAX_NUM_BATCHED_TOKENS=16384 \
setsid bash "$repo/scripts/launch_vast_qwen38_fp8_tp2_nocustomar_mtp1_arc_16k_c8.sh" \
  >"$root/server.log" 2>&1 < /dev/null &
server_pid=$!
printf '%s\n' "$server_pid" >"$root/server.pid"
for _ in $(seq 1 480); do
  kill -0 "$server_pid" 2>/dev/null
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models >"$root/models.json"
tr '\0' ' ' <"/proc/$server_pid/cmdline" >"$root/server.cmdline.txt"
"$host_python" - "$root/server.cmdline.txt" <<'PY'
from pathlib import Path
import sys

command = Path(sys.argv[1]).read_text()
required = {
    "--tensor-parallel-size": "2",
    "--max-model-len": "16384",
    "--max-num-seqs": "8",
    "--max-num-batched-tokens": "16384",
}
for flag, value in required.items():
    if f"{flag} {value}" not in command:
        raise SystemExit(f"server contract mismatch: expected {flag} {value}: {command}")
if '"method":"mtp","num_speculative_tokens":1' not in command:
    raise SystemExit(f"server contract mismatch: MTP K=1 absent: {command}")
print("verified TP2 MTP-1 16K/c8 server contract")
PY

say "running four-task strict prompt-only low-reasoning OpenCode quality gate"
cd "$repo"
"$host_python" -u scripts/run_nvarc_opencode_fallback.py \
  --challenges dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --nvarc-submission eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json \
  --output "$root/submission.json" \
  --records-output "$root/records.json" \
  --scratch-root "$root/scratch" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-27b-fp8 \
  --opencode-variant low \
  --progressive-repair-opencode-variant low \
  --context-size 16384 \
  --output-limit 8192 \
  --stage-timeout 900 \
  --precommit-timeout 1 \
  --recovery-timeout 300 \
  --final-candidate-timeout 300 \
  --reconcile-output-limit 4096 \
  --reconcile-timeout 120 \
  --precommit-reasoning-budget 0 \
  --precommit-output-limit 1 \
  --direct-output-limit 4096 \
  --direct-candidate-output-limit 4096 \
  --final-candidate-reasoning-budget 1024 \
  --airv-mode single \
  --single-code-only \
  --code-only-phase2-prompt \
  --solver-tool-first \
  --job-order visible-sjf \
  --concurrency 8 \
  --deadline-seconds 1500 \
  --final-buffer-seconds 30 \
  --allowed-task-ids "$task_ids" \
  --prompt-only-test-inputs \
  --stop-on-training-pass \
  --opencode-bin /home/jcole75/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-sandbox \
  --sandbox-network-mode landlock
say "MTP K=1 easy4 quality gate terminal"
RUNNER
chmod 0755 "$root/run.sh"
nohup setsid env VAST_REMOTE_ROOT="$root" VAST_TASK_IDS="$task_ids" \
  bash "$root/run.sh" >"$root/nohup.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$root/run.pid"
sleep 2
kill -0 "$(cat "$root/run.pid")"
REMOTE

while true; do
  sync_archive
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then
    break
  fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_root/run.pid') 2>/dev/null"; then
    say "remote process exited without terminal marker"
    exit 30
  fi
  sleep 30
done

sync_archive
(
  cd "$archive"
  sha256sum -c SHA256SUMS
)
remote_rc=$(cat "$archive/TERMINAL.rc")
if [[ "$remote_rc" == 0 && -s "$archive/records.json" ]]; then
  /usr/bin/python3 "$repo/scripts/independent_rescore_opencode_records.py" \
    --records "$archive/records.json" \
    --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
    --output "$archive/independent_score.json"
fi
(
  cd "$archive"
  find . -maxdepth 1 -type f ! -name LOCAL_SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >LOCAL_SHA256SUMS
  sha256sum -c LOCAL_SHA256SUMS
)
say "MTP easy4 quality gate archived rc=$remote_rc; destroying rental early"
destroy_instance
trap - ERR TERM INT
exit "$remote_rc"
