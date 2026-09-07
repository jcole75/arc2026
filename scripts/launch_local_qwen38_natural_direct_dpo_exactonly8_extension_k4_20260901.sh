#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
plan=$repo/docs/experiments/qwen38_natural_direct_dpo_exactonly8_extension_k4_plan_20260901.json
root=$repo/eval_out/qwen38_natural_direct_dpo_exactonly8_extension_k4_20260901
runtime=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
data_scripts=/media/jcole75/8T/1aaa-2026-arc-data/scripts
port=18002
task_ids=$(jq -r '.panel.task_ids | join(",")' "$plan")

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
require_sha() { test "$(sha256sum "$2" | awk '{print $1}')" = "$1"; }

test ! -e "$root"
test "$(jq '.panel.task_ids|length' "$plan")" = 8
require_sha 779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5 "$repo/data/arc-agi-2_training_challenges.json"
require_sha 9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9 "$repo/data/arc-agi-2_training_solutions.json"
require_sha 8f4a5da9abb3f17900da23a90804ebdd510df86beb2318ec0407be11def5029b "$repo/scripts/run_arc2_direct_code_screen_v1.py"
require_sha 64d9f84dc1a3d505239268f4bfb416fe5c7c4ad2d7f4ec13f6813a27b3de2ca9 "$repo/scripts/verify_arc2_direct_candidate_v1.py"
require_sha 06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075 "$runtime/manifest.json"
require_sha 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad "$data_scripts/verify_transformer_code_dataset_v2.py"
require_sha f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 "$data_scripts/verify_transformer_code.py"

remote_metrics=$(ssh -o BatchMode=yes -o ConnectTimeout=8 ubuntu@192.222.56.189 \
  "curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:num_requests_(running|waiting)' || true")
if printf '%s\n' "$remote_metrics" | grep -Eq ' [1-9][0-9]*(\.0)?$'; then
  say 'remote model server is busy; refusing launch'
  exit 1
fi

ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
  -N -L "127.0.0.1:${port}:127.0.0.1:8000" ubuntu@192.222.56.189 &
tunnel_pid=$!
cleanup() { kill "$tunnel_pid" 2>/dev/null || true; wait "$tunnel_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for _ in $(seq 1 30); do
  curl -fsS "http://127.0.0.1:${port}/v1/models" | grep -q qwen38-nvfp4 && break
  sleep 1
done
curl -fsS "http://127.0.0.1:${port}/v1/models" | grep -q qwen38-nvfp4

say 'starting exact-only8 K4 targeted natural-pair extension'
cd "$repo"
PYTHONPATH="$data_scripts" "$runtime/venv/bin/python" scripts/run_arc2_direct_code_screen_v1.py \
  --challenges data/arc-agi-2_training_challenges.json \
  --solutions data/arc-agi-2_training_solutions.json \
  --task-ids "$task_ids" \
  --base-url "http://127.0.0.1:${port}" \
  --model qwen38-nvfp4 \
  --output-dir "$root" \
  --verifier scripts/verify_arc2_direct_candidate_v1.py \
  --verifier-python "$runtime/venv/bin/python" \
  --executor-runtime-manifest "$runtime/manifest.json" \
  --expected-runtime-manifest-sha256 06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075 \
  --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
  --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
  --samples-per-task 4 --concurrency 8 --max-tokens 7936 --seed 20262901 \
  --request-timeout 900 --request-retries 2 --candidate-timeout 2 --candidate-memory-mb 2048
say 'exact-only8 K4 targeted extension complete'
