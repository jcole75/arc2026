#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote=ubuntu@192.222.56.189
bundle=$repo/docs/experiments/qwen27_loo_code_screen_dev16_20260919
root=$repo/eval_out/qwen27_loo_code_screen_dev16_confirmation_20260919_v1
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_loo_code_screen_dev16_confirmation_20260919_v1_server
remote_launcher=/lambda/nfs/east-3/arc2026-drm/control/serve_gh200_qwen27_loo_dev16_confirmation_20260919.sh
runtime=/media/jcole75/8T/1aaa-2026-arc-data/work/reference/executor_runtimes/cpython312-numpy235
frozen_code=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2/code
runner=$repo/scripts/run_arc2_direct_code_screen_v1.py
verifier=$repo/scripts/verify_arc2_direct_candidate_v1.py
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
tunnel_pid=

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  [[ -z ${tunnel_pid:-} ]] || kill "$tunnel_pid" 2>/dev/null || true
  ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then printf 'rc=%s\n' "$rc" >"$root/FAILED" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$root" ]]
mkdir -p "$root/code"
cp "$runner" "$root/code/"
cp "$verifier" "$root/code/"
cp "$frozen_code/verify_transformer_code.py" "$root/code/"
cp "$frozen_code/verify_transformer_code_dataset_v2.py" "$root/code/"
cp "$frozen_code/build_transformer_code_sft_v2.py" "$root/code/"
cp "$bundle"/*.json "$root/"
python3 -m py_compile "$root/code/run_arc2_direct_code_screen_v1.py" "$root/code/verify_arc2_direct_candidate_v1.py"

scp "${ssh_opts[@]}" "$repo/scripts/serve_gh200_qwen27_loo_dev16_confirmation_20260919.sh" "$remote:$remote_launcher"
ssh "${ssh_opts[@]}" "$remote" "chmod 755 '$remote_launcher'; rm -rf '$server_root'; tmux new-session -d -s qwen27_loo_code_screen_dev16_confirmation_20260919 'bash $remote_launcher'"
for _ in $(seq 1 7200); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY'" >/dev/null 2>&1 && break
  if ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/FAILED'" >/dev/null 2>&1; then
    ssh "${ssh_opts[@]}" "$remote" "cat '$server_root/FAILED'; tail -100 '$server_root/server.log'"
    exit 71
  fi
  sleep 2
done
ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY'"

ssh "${ssh_opts[@]}" -N -L 18044:127.0.0.1:8044 "$remote" &
tunnel_pid=$!
for _ in $(seq 1 60); do
  curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null

task_ids=$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["task_ids"]))' "$root/manifest.json")
PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/run_arc2_direct_code_screen_v1.py" \
  --challenges "$root/masked_challenges.json" \
  --solutions "$root/heldout_training_solutions.json" \
  --task-ids "$task_ids" --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$root/screen" --verifier "$root/code/verify_arc2_direct_candidate_v1.py" \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 1491da1cfd3a718f890cce89e9a8de29b3bac256d20255b56ee803c00d9bdd3d \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --samples-per-task 1 --concurrency 15 --max-tokens 4096 --seed 20260919 \
  --request-timeout 600 --request-retries 1 --candidate-timeout 2 --candidate-memory-mb 2048 \
  >"$root/run.log" 2>&1

python3 "$repo/scripts/analyze_qwen27_loo_code_screen_dev16_confirmation_20260919.py" \
  --screen "$root/screen/summary.json" \
  --pair-result "$repo/docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.json" \
  --output "$root/RESULT.json" \
  --markdown "$root/RESULT.md"

touch "$root/COMPLETE"
ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'"
for _ in $(seq 1 120); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL'" >/dev/null 2>&1 && break
  sleep 2
done
