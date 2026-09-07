#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
plan=$repo/docs/experiments/architects_lladamix_s175k_4bit_nvarc_v2_qlora_curve200_arc15_dev10_local3090_plan_20260902.json
runner=$repo/scripts/run_architects_llada_nvarc_v2_continuation.py
auditor=$repo/scripts/audit_architects_lladamix_qlora_dev_curve.py
dataset=/media/jcole75/8T/arc2026-data/nvarc-v2-balanced-sample-20260831/nvarc_v2_allshard_sample.parquet
receipt=/media/jcole75/8T/arc2026-data/nvarc-v2-balanced-sample-20260831/nvarc_v2_allshard_sample_receipt.json
challenges=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
model=/media/jcole75/8T/arc2026-models/kaggle/dfranzen-lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit-v1/model
overlay=/media/jcole75/8T/arc2026-runtime/lladamix-qlora-py312-cu128-v1/site-packages
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_s175k_4bit_nvarc_v2_qlora_curve200_arc15_dev10_local3090_20260902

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

exec 9>/tmp/arc-local3090-exclusive.lock
flock -n 9 || {
  echo "local RTX 3090 ownership lock is already held" >&2
  exit 1
}

require_hash dbfb17f4628aca4da820cf52427e3be442f6cdfe0ab2eb49d61a5753f188c7e0 "$plan"
require_hash ca5c7ec82bfbdeb5c3dc236570d13149f9a258ca3a10647813c512d93bc075ff "$runner"
require_hash 76bd42d257a2526c926d26d4677911f091623d0004a95abbb716f88f94d024d5 "$auditor"
require_hash be268ff4a5a613af694cf7f8da96d0a25649625dbb0893d65f374ac7c0e6f23d "$dataset"
require_hash 1f5c185344d715198c78d19bf78271be49a82ca6c0d76650e998d47a06f9a9a2 "$receipt"
require_hash eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 "$challenges"
require_hash a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 "$solutions"

[[ -d "$overlay" ]] || { echo "missing pinned Python overlay" >&2; exit 1; }
[[ -f "$model/model.safetensors" ]] || { echo "missing model" >&2; exit 1; }
[[ ! -e "$root" ]] || { echo "refusing existing run root: $root" >&2; exit 1; }

mapfile -t compute_pids < <(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
    sed '/^[[:space:]]*$/d'
)
if ((${#compute_pids[@]})); then
  printf 'refusing occupied RTX 3090; compute PIDs: %s\n' "${compute_pids[*]}" >&2
  exit 1
fi
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ ! "$free_mib" =~ ^[0-9]+$ ]] || ((free_mib < 22000)); then
  echo "insufficient free VRAM: ${free_mib:-unknown} MiB" >&2
  exit 1
fi
root_free_kb=$(df -Pk "$repo" | awk 'NR==2 {print $4}')
archive_free_kb=$(df -Pk /media/jcole75/8T | awk 'NR==2 {print $4}')
((root_free_kb >= 10 * 1024 * 1024)) || { echo "less than 10 GiB free on root" >&2; exit 1; }
((archive_free_kb >= 100 * 1024 * 1024)) || { echo "less than 100 GiB free on 8T" >&2; exit 1; }

mkdir -p "$root"
nvidia-smi -q -x > "$root/GPU_BEFORE.xml"
cp "$plan" "$root/plan.json"
cat > "$root/LAUNCH_RECEIPT.json" <<EOF
{
  "schema": "architects-lladamix-local3090-launch-receipt-v1",
  "launched_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "plan_sha256": "dbfb17f4628aca4da820cf52427e3be442f6cdfe0ab2eb49d61a5753f188c7e0",
  "runner_sha256": "ca5c7ec82bfbdeb5c3dc236570d13149f9a258ca3a10647813c512d93bc075ff",
  "auditor_sha256": "76bd42d257a2526c926d26d4677911f091623d0004a95abbb716f88f94d024d5",
  "gpu_free_mib_before": $free_mib,
  "compute_pids_before": [],
  "solutions_available_to_generation": false
}
EOF

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$overlay:$repo"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TMPDIR=/tmp

set +e
/home/jcole75/arc2026/.venv/bin/python "$runner" \
  --plan "$plan" \
  --dataset "$dataset" \
  --dataset-receipt "$receipt" \
  --challenges "$challenges" \
  --model "$model" \
  --output-dir "$root/run" \
  > >(tee "$root/run.log") 2>&1
status=${PIPESTATUS[0]}
set -e
nvidia-smi -q -x > "$root/GPU_AFTER.xml" || true
if ((status != 0)); then
  printf '%s\n' "$status" > "$root/FAILED"
  exit "$status"
fi

/home/jcole75/arc2026/.venv/bin/python "$auditor" \
  --root "$root/run" \
  --plan "$plan" \
  --dataset "$dataset" \
  --dataset-receipt "$receipt" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --runner "$runner" \
  | tee "$root/audit.log"

cp "$root/run/AUDIT.json" "$root/AUDIT.json"
cp "$root/run/SHA256SUMS" "$root/RUN_SHA256SUMS"
sha256sum \
  "$root/AUDIT.json" \
  "$root/GPU_BEFORE.xml" \
  "$root/GPU_AFTER.xml" \
  "$root/LAUNCH_RECEIPT.json" \
  "$root/plan.json" \
  "$root/RUN_SHA256SUMS" \
  "$root/run.log" \
  > "$root/SHA256SUMS"
sha256sum "$root/AUDIT.json" | awk '{print $1}' > "$root/AUDIT_COMPLETE"
chmod -R a-w "$root"
