#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

repo=/home/jcole75/arc2026
plan=$repo/docs/experiments/architects_lladamix_step0_adaptive_airv_nvarc_residual8_local3090_plan_20260902.json
runner=$repo/scripts/run_architects_lladamix_step0_adaptive_airv_residual.py
scorer=$repo/scripts/audit_architects_lladamix_step0_adaptive_airv_residual.py
llada_runner=$repo/src/modules/architects_llada_runner.py
ttt_helper=$repo/scripts/run_architects_llada_ttt_curve.py
test_file=$repo/tests/test_architects_lladamix_step0_adaptive_airv_residual.py
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
model=/media/jcole75/8T/arc2026-models/kaggle/dfranzen-lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit-v1/model
adapter=/media/jcole75/8T/arc2026-runs/architects_lladamix_s175k_4bit_nvarc_v2_qlora_curve200_arc15_dev10_local3090_retry1_20260902/run/checkpoint-000000
overlay=/media/jcole75/8T/arc2026-runtime/lladamix-qlora-py312-cu128-v1/site-packages
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_step0_adaptive_airv_nvarc_residual8_local3090_retry2_20260902
python=$repo/.venv/bin/python

require_hash() {
  local expected=$1
  local path=$2
  local actual
  actual=$(sha256sum "$path" | awk '{print $1}')
  [[ "$actual" == "$expected" ]] || {
    echo "hash mismatch: $path expected=$expected actual=$actual" >&2
    exit 1
  }
}

on_exit() {
  local rc=$?
  trap - EXIT
  if ((rc != 0)) && [[ -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" >"$root/FAILED" || true
    nvidia-smi -q -x >"$root/GPU_AFTER_FAILURE.xml" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

exec 9>/tmp/arc-local3090-exclusive.lock
flock -n 9 || {
  echo "local RTX 3090 ownership lock is already held" >&2
  exit 1
}

mountpoint -q /media/jcole75/8T || { echo "8T archive mount is unavailable" >&2; exit 1; }
[[ "$(id -un)" == jcole75 ]] || { echo "unexpected launch user" >&2; exit 1; }
[[ ! -e "$root" ]] || { echo "refusing existing run root: $root" >&2; exit 1; }
[[ -d "$overlay" && -x "$python" ]] || { echo "missing pinned Python runtime" >&2; exit 1; }

require_hash d9ab127ea8233183b4e23bdd2304e1e03515bb7763669c1244925a4cf7510091 "$plan"
require_hash b0b56f35b2da95f14ae47b6197d9265f6aeb0d47ad9df155e2f75ad1d0759c45 "$runner"
require_hash 2b6b370c3c42a8d75eac0cefa4d11ce618f84ef119912d601fcc2c5364952909 "$scorer"
require_hash 1ac997224af25ca294c3f706f642a5b2c10dd96c9166de052970035480c4f1ea "$llada_runner"
require_hash 3b414b8503328d39adce9289bef05015b20d90ee3f3f2ffaa64b719180a52df7 "$ttt_helper"
require_hash 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c "$challenges"
require_hash ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 "$solutions"

check_gpu_capacity() {
  local -a compute_pids suspicious_processes
  mapfile -t compute_pids < <(
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
      sed '/^[[:space:]]*$/d'
  )
  if ((${#compute_pids[@]})); then
    printf 'refusing occupied RTX 3090; compute PIDs: %s\n' "${compute_pids[*]}" >&2
    return 1
  fi
  mapfile -t suspicious_processes < <(
    ps -eo pid=,args= |
      awk '$0 ~ /scripts\/run_(nvarc|architects_llada)/ && $0 !~ /step0_adaptive_airv_residual/ {print}'
  )
  if ((${#suspicious_processes[@]})); then
    printf 'refusing probable local-GPU owner before NVML registration: %s\n' "${suspicious_processes[*]}" >&2
    return 1
  fi
}

check_gpu_capacity
sleep 15
check_gpu_capacity
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ ! "$free_mib" =~ ^[0-9]+$ ]] || ((free_mib < 22000)); then
  echo "insufficient free VRAM: ${free_mib:-unknown} MiB" >&2
  exit 1
fi
root_free_kb=$(df -Pk "$repo" | awk 'NR==2 {print $4}')
archive_free_kb=$(df -Pk /media/jcole75/8T | awk 'NR==2 {print $4}')
((root_free_kb >= 10 * 1024 * 1024)) || { echo "less than 10 GiB free on root" >&2; exit 1; }
((archive_free_kb >= 100 * 1024 * 1024)) || { echo "less than 100 GiB free on 8T" >&2; exit 1; }

mkdir -p "$root/source"
install -m 0444 "$plan" "$runner" "$scorer" "$llada_runner" "$ttt_helper" "$test_file" "$root/source/"
cp --reflink=auto "$plan" "$root/plan.json"
date -u +%Y-%m-%dT%H:%M:%SZ >"$root/STARTED"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
jq -n \
  --arg launched_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --arg plan_sha256 d9ab127ea8233183b4e23bdd2304e1e03515bb7763669c1244925a4cf7510091 \
  --arg runner_sha256 b0b56f35b2da95f14ae47b6197d9265f6aeb0d47ad9df155e2f75ad1d0759c45 \
  --arg scorer_sha256 2b6b370c3c42a8d75eac0cefa4d11ce618f84ef119912d601fcc2c5364952909 \
  --argjson gpu_free_mib_before "$free_mib" \
  '{
    schema: "architects-lladamix-step0-adaptive-airv-residual8-launch-v1",
    launched_at: $launched_at,
    plan_sha256: $plan_sha256,
    runner_sha256: $runner_sha256,
    scorer_sha256: $scorer_sha256,
    gpu_free_mib_before: $gpu_free_mib_before,
    compute_pids_before: [],
    solution_labels_available_to_generation: false,
    generation_hard_timeout_seconds: 1500,
    service_hard_timeout_seconds: 1800
  }' >"$root/LAUNCH_RECEIPT.json"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$overlay:$repo"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/tmp

set +e
timeout --signal=TERM --kill-after=60 1500 "$python" -u "$runner" \
  --plan "$plan" \
  --challenges "$challenges" \
  --model "$model" \
  --initial-adapter "$adapter" \
  --output-dir "$root/run" \
  > >(tee "$root/run.log") 2>&1
status=$?
set -e
if ((status != 0)); then
  exit "$status"
fi
[[ -f "$root/run/COMPLETE" ]] || { echo "generation returned without COMPLETE" >&2; exit 1; }

"$python" -u "$scorer" \
  --plan "$plan" \
  --run-root "$root/run" \
  --solutions "$solutions" \
  --output-dir "$root/audit" \
  | tee "$root/audit.log"

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -u +%Y-%m-%dT%H:%M:%SZ >"$root/COMPLETE"
sha256sum "$root/audit/AUDIT.json" | awk '{print $1}' >"$root/AUDIT_COMPLETE"
(
  cd "$root"
  manifest_tmp=$(mktemp)
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest_tmp"
  mv "$manifest_tmp" SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
chmod -R a-w "$root"
trap - EXIT
