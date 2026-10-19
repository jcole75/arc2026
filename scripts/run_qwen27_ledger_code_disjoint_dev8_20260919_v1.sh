#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_name=${ARC_RUN_NAME:-qwen27_ledger_code_disjoint_dev8_20260919_v1}
ledger_prompt_mode=${ARC_LEDGER_MODE:-basic}
root=$repo/eval_out/$run_name
remote=ubuntu@192.222.56.189
server_root=/lambda/nfs/east-3/arc2026-drm/runs/${run_name}_server
remote_launcher=/lambda/nfs/east-3/arc2026-drm/control/serve_${run_name}.sh
bundle=${ARC_BUNDLE:-$repo/docs/experiments/qwen27_ledger_code_disjoint_dev8_20260919}
runtime=/media/jcole75/8T/1aaa-2026-arc-data/work/reference/executor_runtimes/cpython312-numpy235
frozen_code=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2/code
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
tunnel_pid=
watcher_pid=

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  [[ -z ${tunnel_pid:-} ]] || kill "$tunnel_pid" 2>/dev/null || true
  [[ -z ${watcher_pid:-} ]] || kill "$watcher_pid" 2>/dev/null || true
  ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then printf 'rc=%s\n' "$rc" >"$root/FAILED" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$root" ]]
mkdir -p "$root/code"
cp "$repo/scripts/run_arc2_ledger_code_multiseq_v1.py" "$root/code/"
cp "$repo/scripts/run_arc2_direct_code_multiseq_v1.py" "$root/code/"
cp "$repo/scripts/run_arc2_direct_code_screen_v1.py" "$root/code/"
cp "$repo/scripts/verify_arc2_direct_candidate_v1.py" "$root/code/"
cp "$frozen_code/verify_transformer_code.py" "$root/code/"
cp "$frozen_code/verify_transformer_code_dataset_v2.py" "$root/code/"
cp "$frozen_code/build_transformer_code_sft_v2.py" "$root/code/"
cp "$bundle"/*.json "$root/"
python3 -m py_compile "$root/code"/*.py
date +%s >"$root/STARTED_UNIX"

scp -q "${ssh_opts[@]}" "$repo/scripts/serve_gh200_qwen27_direct_ablation.sh" "$remote:$remote_launcher"
ssh "${ssh_opts[@]}" "$remote" "chmod 755 '$remote_launcher'; rm -rf '$server_root'; tmux new-session -d -s '$run_name' 'ARC_RUN_NAME=$run_name bash $remote_launcher'"
for _ in $(seq 1 600); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY_UNIX'" >/dev/null 2>&1 && break
  if ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/FAILED'" >/dev/null 2>&1; then
    ssh "${ssh_opts[@]}" "$remote" "cat '$server_root/FAILED'; tail -100 '$server_root/server.log' 2>/dev/null || true"
    exit 71
  fi
  sleep 2
done
ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY_UNIX'"
ssh "${ssh_opts[@]}" -N -L 18044:127.0.0.1:8044 "$remote" &
tunnel_pid=$!
for _ in $(seq 1 60); do
  curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null

(
  for _ in $(seq 1 1800); do
    if [[ -f "$root/search/GENERATION_COMPLETE" ]]; then
      ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'"
      date +%s >"$root/GPU_RELEASE_REQUESTED_UNIX"
      exit 0
    fi
    sleep 1
  done
  exit 72
) &
watcher_pid=$!

task_ids=$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["task_ids"]))' "$root/manifest.json")
PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/run_arc2_ledger_code_multiseq_v1.py" \
  --challenges "$root/challenges.json" --solutions "$root/solutions.json" \
  --task-ids "$task_ids" --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$root/search" --verifier "$root/code/verify_arc2_direct_candidate_v1.py" \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 1491da1cfd3a718f890cce89e9a8de29b3bac256d20255b56ee803c00d9bdd3d \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --samples-per-task 4 --task-concurrency 8 --code-concurrency 32 \
  --ledger-max-tokens 384 --code-max-tokens 2048 --temperature 0.8 --top-p 0.95 \
  --ledger-prompt-mode "$ledger_prompt_mode" \
  --seed 20260929 --request-timeout 1200 --request-retries 1 \
  --candidate-timeout 2 --candidate-memory-mb 2048 >"$root/search.log" 2>&1

wait "$watcher_pid"
watcher_pid=
for _ in $(seq 1 120); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL_UNIX'" >/dev/null 2>&1 && break
  sleep 2
done
ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL_UNIX'"
date +%s >"$root/CLEANUP_CONFIRMED_UNIX"
python3 "$repo/scripts/analyze_arc2_sample_budget_v1.py" "$root" >"$root/sample_budget.log"
touch "$root/COMPLETE"
