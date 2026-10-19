#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote=ubuntu@192.222.56.189
source_root=$repo/eval_out/qwen27_loo_code_screen_dev16_confirmation_20260919_v1
root=$repo/eval_out/qwen27_loo_code_repair_all_outputs_dev16_20260919_v2
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_loo_code_repair_all_outputs_dev16_20260919_v2_server
remote_launcher=/lambda/nfs/east-3/arc2026-drm/control/serve_gh200_qwen27_loo_repair_all_outputs_dev16_20260919.sh
runtime=/media/jcole75/8T/1aaa-2026-arc-data/work/reference/executor_runtimes/cpython312-numpy235
frozen_code=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2/code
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
cp "$source_root/masked_challenges.json" "$root/"
cp "$source_root/heldout_training_solutions.json" "$root/"
cp "$repo/eval_out/qwen27_loo_code_repair_outputs_dev16_20260919_v1/repair_receipts_all_outputs_v3.jsonl" "$root/"
cp "$repo/scripts/run_arc2_direct_code_repair_pass_v2.py" "$root/code/"
cp "$repo/scripts/run_arc2_direct_code_screen_v1.py" "$root/code/"
cp "$repo/scripts/verify_arc2_direct_candidate_v1.py" "$root/code/"
cp "$frozen_code/verify_transformer_code.py" "$root/code/"
cp "$frozen_code/verify_transformer_code_dataset_v2.py" "$root/code/"
cp "$frozen_code/build_transformer_code_sft_v2.py" "$root/code/"
python3 -m py_compile "$root/code"/*.py

scp "${ssh_opts[@]}" "$repo/scripts/serve_gh200_qwen27_loo_repair_all_outputs_dev16_20260919.sh" "$remote:$remote_launcher"
ssh "${ssh_opts[@]}" "$remote" "chmod 755 '$remote_launcher'; rm -rf '$server_root'; tmux new-session -d -s qwen27_loo_code_repair_all_outputs_dev16_20260919 'bash $remote_launcher'"
for _ in $(seq 1 1200); do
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

PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/run_arc2_direct_code_repair_pass_v2.py" \
  --challenges "$root/masked_challenges.json" \
  --solutions "$root/heldout_training_solutions.json" \
  --repair-receipts "$root/repair_receipts_all_outputs_v3.jsonl" \
  --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$root/repair" --verifier "$root/code/verify_arc2_direct_candidate_v1.py" \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 1491da1cfd3a718f890cce89e9a8de29b3bac256d20255b56ee803c00d9bdd3d \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --concurrency 15 --max-tokens 4096 --seed 20260920 \
  --request-timeout 600 --request-retries 1 --candidate-timeout 2 --candidate-memory-mb 2048 \
  >"$root/run.log" 2>&1

touch "$root/COMPLETE"
ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'"
for _ in $(seq 1 120); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL'" >/dev/null 2>&1 && break
  sleep 2
done
