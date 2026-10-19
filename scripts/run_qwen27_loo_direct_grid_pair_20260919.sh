#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote=ubuntu@192.222.56.189
public_source=$repo/eval_out/qwen27_loo_code_screen_public30_20260919_v1
confirm_source=$repo/eval_out/qwen27_loo_code_screen_dev16_confirmation_20260919_v1
public_root=$repo/eval_out/qwen27_loo_direct_grid_public30_20260919_v1
confirm_root=$repo/eval_out/qwen27_loo_direct_grid_dev16_20260919_v1
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_loo_direct_grid_pair_20260919_v1_server
remote_launcher=/lambda/nfs/east-3/arc2026-drm/control/serve_gh200_qwen27_loo_direct_grid_pair_20260919.sh
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
tunnel_pid=

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  [[ -z ${tunnel_pid:-} ]] || kill "$tunnel_pid" 2>/dev/null || true
  ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then
    printf 'rc=%s\n' "$rc" >"$public_root/FAILED" 2>/dev/null || true
    printf 'rc=%s\n' "$rc" >"$confirm_root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$public_root" && ! -e "$confirm_root" ]]
mkdir -p "$public_root" "$confirm_root"
cp "$public_source/masked_challenges.json" "$public_root/"
cp "$public_source/heldout_training_solutions.json" "$public_root/"
cp "$confirm_source/masked_challenges.json" "$confirm_root/"
cp "$confirm_source/heldout_training_solutions.json" "$confirm_root/"
cp "$repo/scripts/run_arc2_loo_direct_grid_v1.py" "$public_root/"
cp "$repo/scripts/run_arc2_loo_direct_grid_v1.py" "$confirm_root/"
python3 -m py_compile "$repo/scripts/run_arc2_loo_direct_grid_v1.py"

scp "${ssh_opts[@]}" "$repo/scripts/serve_gh200_qwen27_loo_direct_grid_pair_20260919.sh" "$remote:$remote_launcher"
ssh "${ssh_opts[@]}" "$remote" "chmod 755 '$remote_launcher'; rm -rf '$server_root'; tmux new-session -d -s qwen27_loo_direct_grid_pair_20260919 'bash $remote_launcher'"
for _ in $(seq 1 1200); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY'" >/dev/null 2>&1 && break
  if ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/FAILED'" >/dev/null 2>&1; then
    ssh "${ssh_opts[@]}" "$remote" "cat '$server_root/FAILED'"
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

python3 "$repo/scripts/run_arc2_loo_direct_grid_v1.py" \
  --challenges "$public_root/masked_challenges.json" \
  --solutions "$public_root/heldout_training_solutions.json" \
  --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$public_root/screen" --concurrency 15 --max-tokens 4096 --seed 20260923 \
  >"$public_root/run.log" 2>&1
python3 "$repo/scripts/run_arc2_loo_direct_grid_v1.py" \
  --challenges "$confirm_root/masked_challenges.json" \
  --solutions "$confirm_root/heldout_training_solutions.json" \
  --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$confirm_root/screen" --concurrency 15 --max-tokens 4096 --seed 20260923 \
  >"$confirm_root/run.log" 2>&1

touch "$public_root/COMPLETE" "$confirm_root/COMPLETE"
ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'"
for _ in $(seq 1 120); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL'" >/dev/null 2>&1 && break
  sleep 2
done
