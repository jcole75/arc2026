#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote=ubuntu@192.222.56.189
root=$repo/eval_out/qwen27_greenblatt_fulltrain_multiseq4_contract_dev16_20260919_v2
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq4_contract_dev16_20260919_v2_server
runtime=/media/jcole75/8T/1aaa-2026-arc-data/work/reference/executor_runtimes/cpython312-numpy235
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
tunnel_pid=

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  [[ -z ${tunnel_pid:-} ]] || kill "$tunnel_pid" 2>/dev/null || true
  ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then printf 'rc=%s\n' "$rc" >"$root/REPAIR_FAILED" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

for _ in $(seq 1 240); do
  [[ -f "$root/SEARCH_COMPLETE" ]] && break
  [[ ! -f "$root/FAILED" ]] || exit 70
  sleep 5
done
[[ -f "$root/SEARCH_COMPLETE" ]]
[[ ! -e "$root/selection.json" ]]
cp "$repo/scripts/diagnose_arc2_candidate_outputs_v1.py" "$root/code/"
cp "$repo/scripts/select_arc2_multiseq_augmented_candidates_v1.py" "$root/code/"
cp "$repo/scripts/run_arc2_reasoning_repair_selected_v1.py" "$root/code/"
python3 -m py_compile "$root/code"/*.py

PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/select_arc2_multiseq_augmented_candidates_v1.py" \
  --scored-attempts "$root/search/generation_attempts.jsonl" \
  --challenges "$root/challenges.json" \
  --output "$root/selection.json" \
  --diagnostic "$root/code/diagnose_arc2_candidate_outputs_v1.py" \
  --diagnostic-python "$runtime/venv/bin/python" \
  --verifier-module "$root/code/verify_transformer_code_dataset_v2.py" \
  --sandbox-module "$root/code/verify_transformer_code.py" \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --timeout 2 --memory-mb 2048 \
  >"$root/selection.log" 2>&1

ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/READY'; test ! -f '$server_root/TERMINAL'"
ssh "${ssh_opts[@]}" -N -L 18044:127.0.0.1:8044 "$remote" &
tunnel_pid=$!
for _ in $(seq 1 60); do
  curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS --max-time 3 http://127.0.0.1:18044/health >/dev/null

PYTHONPATH="$root/code" "$runtime/venv/bin/python" "$root/code/run_arc2_reasoning_repair_selected_v1.py" \
  --challenges "$root/challenges.json" \
  --solutions "$root/solutions.json" \
  --selection "$root/selection.json" \
  --base-url http://127.0.0.1:18044 --model qwen38-nvfp4 \
  --output-dir "$root/reasoning_repair" --verifier "$root/code/verify_arc2_direct_candidate_v1.py" \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 1491da1cfd3a718f890cce89e9a8de29b3bac256d20255b56ee803c00d9bdd3d \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --concurrency 15 --max-tokens 16384 --seed 20260926 \
  --request-timeout 1800 --request-retries 1 --candidate-timeout 2 --candidate-memory-mb 2048 \
  >"$root/reasoning_repair.log" 2>&1

date +%s >"$root/GENERATION_AND_SCORING_FINISHED_UNIX"
ssh "${ssh_opts[@]}" "$remote" "touch '$server_root/STOP'"
for _ in $(seq 1 120); do
  ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL'" >/dev/null 2>&1 && break
  sleep 2
done

ssh "${ssh_opts[@]}" "$remote" "test -f '$server_root/TERMINAL'"
date +%s >"$root/FINISHED_UNIX"
touch "$root/COMPLETE"
