#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/qwen38_natural_direct_dpo_mine48_k8_20260901
runtime=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
data_scripts=/media/jcole75/8T/1aaa-2026-arc-data/scripts
port=18000
task_ids=3c9b0459,74dd1130,9565186b,a85d4709,ed36ccf7,8be77c9e,c8f0f002,d511f180,88a62173,be03b35f,e633a9e5,4cd1b7b2,87ab05b8,9968a131,46442a0e,b1948b0a,6e02f1e3,6d0aefbc,ca8de6ea,60c09cac,b7256dcd,9dfd6313,6fa7a44f,a9f96cdd,2072aba6,62c24649,a79310a0,f76d97a5,aedd82e4,9af7a82c,bdad9b1f,8abad3cf,9172f3a0,4c4377d9,833dafe3,3618c87e,e3fe1151,e133d23d,fafffa47,dae9d2b5,67e8384a,3aa6fb7a,aabf363d,5614dbcf,db3e9e38,f2829549,3979b1a8,ed98d772

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
require_sha() {
  local expected=$1 path=$2
  test "$(sha256sum "$path" | awk '{print $1}')" = "$expected"
}

test ! -e "$root"
test -x "$runtime/venv/bin/python"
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
  say 'remote model server is busy; refusing handoff'
  exit 1
fi

ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
  -N -L "127.0.0.1:${port}:127.0.0.1:8000" ubuntu@192.222.56.189 &
tunnel_pid=$!
cleanup() {
  kill "$tunnel_pid" 2>/dev/null || true
  wait "$tunnel_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${port}/v1/models" | grep -q qwen38-nvfp4; then
    break
  fi
  sleep 1
done
curl -fsS "http://127.0.0.1:${port}/v1/models" | grep -q qwen38-nvfp4

say 'starting 48-task K8 natural direct-code mining screen'
cd "$repo"
PYTHONPATH="$data_scripts" "$runtime/venv/bin/python" \
  scripts/run_arc2_direct_code_screen_v1.py \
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
  --samples-per-task 8 \
  --concurrency 16 \
  --max-tokens 7936 \
  --seed 20260901 \
  --request-timeout 900 \
  --request-retries 2 \
  --candidate-timeout 2 \
  --candidate-memory-mb 2048
say 'natural direct-code mining screen complete'
