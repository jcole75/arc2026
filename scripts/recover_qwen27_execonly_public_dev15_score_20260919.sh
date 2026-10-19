#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/qwen27_execonly_public_dev15_k4_2048_20260919_v1
runtime=/media/jcole75/8T/1aaa-2026-arc-data/work/reference/executor_runtimes/cpython312-numpy235
remote=ubuntu@192.222.56.189
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_execonly_public_dev15_k4_2048_20260919_v1_server

cp "$repo/scripts/score_arc2_saved_multiseq_v1.py" "$root/code/"
python3 -m py_compile "$root/code/score_arc2_saved_multiseq_v1.py"
PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/score_arc2_saved_multiseq_v1.py" "$root" \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 1491da1cfd3a718f890cce89e9a8de29b3bac256d20255b56ee803c00d9bdd3d \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --candidate-timeout 2 --candidate-memory-mb 2048 >"$root/recovered_score.log" 2>&1
scp -q -o BatchMode=yes -o ConnectTimeout=10 \
  "$remote:$server_root/TERMINAL_UNIX" "$root/CLEANUP_CONFIRMED_UNIX"
python3 "$repo/scripts/analyze_arc2_sample_budget_v1.py" "$root" >"$root/sample_budget.log"
touch "$root/COMPLETE"
