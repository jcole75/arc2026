#!/usr/bin/env bash
set -Eeuo pipefail

# Post-install gate for the local3090 NVARC one-task timing profile. This file
# is inert until explicitly run. It never restarts the installer, downloads a
# model, opens solution labels, or chooses a score. The service wait is
# intentionally unbounded so a slow Torch install is not mislabeled as a
# runtime failure.

repo=/home/jcole75/arc2026
unit=arc-nvarc93k-runtime-install-fixed-20260908.service
runtime="$repo/work/runtime/nvarc93k-kaggle2025-py311"
validator="$repo/scripts/validate_nvarc93k_runtime_20260908.py"
runtime_manifest="$runtime/provenance/diagnostic-runtime-manifest.json"
patch="$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/recovered_kaggle_utility_20260908/qwen3.patch"
wheel="$repo/work/runtime/nvarc93k-wheelhouse-20260908/flash_attn-2.8.2+cu128torch2.8-cp311-cp311-linux_x86_64.whl"
lock_path="$repo/work/runtime/arc-local3090-research.lock"
profile_root=/media/jcole75/8T/arc2026-runs/uno_nvarc_qwen3_4b_stage_profile_20260908
validation_output="$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_RUNTIME_VALIDATION.json"
canary_output="$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_GPU_CANARY.json"
controller_output="$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_STAGE_PROFILE_CONTROLLER.json"
gpu_index=0
profile_extract="$profile_root.extract"
profile_cache="$profile_root.cache"

while (($#)); do
  case "$1" in
    --unit) unit="$2"; shift 2 ;;
    --gpu-index) gpu_index="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage: run_nvarc93k_postinstall_profile_20260908.sh [--unit UNIT] [--gpu-index N]

Wait for the already-running installer, validate the completed diagnostic
runtime, acquire the local3090 research lock, run a model-free CUDA/Flash-
Attention canary, then run the preregistered one-task normal-TTT no-score
timing profile. No step starts until the preceding gate succeeds.
EOF
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

wait_for_install() {
  while :; do
    state=$(systemctl --user show --value --property=ActiveState "$unit" 2>/dev/null || true)
    case "$state" in
      active|activating|reloading|deactivating)
        sleep 10
        ;;
      inactive|failed)
        result=$(systemctl --user show --value --property=ExecMainStatus "$unit" 2>/dev/null || true)
        [[ "$result" == "0" ]] || {
          echo "installer unit ended unsuccessfully: state=$state status=$result" >&2
          return 1
        }
        return 0
        ;;
      "")
        echo "installer unit is unavailable: $unit" >&2
        return 1
        ;;
      *)
        echo "unexpected installer unit state: $state" >&2
        return 1
        ;;
    esac
  done
}

assert_empty_gpu() {
  command -v nvidia-smi >/dev/null || {
    echo "nvidia-smi is required for the explicit compute-app empty-GPU gate" >&2
    return 1
  }
  compute_apps=$(nvidia-smi -i "$gpu_index" \
    --query-compute-apps=pid,process_name,used_gpu_memory \
    --format=csv,noheader,nounits)
  if [[ -n "$(printf '%s\n' "$compute_apps" | sed '/^[[:space:]]*$/d')" ]]; then
    echo "GPU $gpu_index has active compute applications: $compute_apps" >&2
    return 1
  fi
}

mountpoint -q /media/jcole75/8T || {
  echo "required 8T mount is unavailable" >&2
  exit 1
}
if [[ -e "$profile_root" || -e "$profile_extract" ]]; then
  echo "refusing to reuse existing profile or extract directory: $profile_root / $profile_extract" >&2
  exit 1
fi
mkdir -p "$(dirname "$validation_output")"
wait_for_install
python3 "$validator" \
  --runtime-root "$runtime" \
  --manifest "$runtime_manifest" \
  --patch "$patch" \
  --wheel "$wheel" \
  --mode cpu \
  --output "$validation_output"

exec 9>"$lock_path"
flock -w 7200 9 || {
  echo "local3090 research lock was not acquired within 7200 seconds: $lock_path" >&2
  exit 1
}
assert_empty_gpu
python3 "$validator" \
  --runtime-root "$runtime" \
  --manifest "$runtime_manifest" \
  --patch "$patch" \
  --wheel "$wheel" \
  --mode gpu-canary \
  --execute-gpu-canary \
  --cuda-visible-devices "$gpu_index" \
  --output "$canary_output"
assert_empty_gpu

mkdir -p \
  "$profile_extract" \
  "$profile_cache/triton" \
  "$profile_cache/torch" \
  "$profile_cache/huggingface/hub" \
  "$profile_cache/huggingface/datasets" \
  "$profile_cache/xdg" \
  "$profile_cache/tmp" \
  "$profile_cache/unsloth_offload"
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
panel="$repo/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json"
timing_notebook="$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/qwen-4b-step93000-timing.ipynb"
profile_started=$(date +%s.%N)
set +e
CUDA_VISIBLE_DEVICES="$gpu_index" \
TRITON_PTXAS_PATH="$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas" \
TRITON_CACHE_DIR="$profile_cache/triton" \
TORCH_HOME="$profile_cache/torch" \
HF_HOME="$profile_cache/huggingface" \
HF_HUB_CACHE="$profile_cache/huggingface/hub" \
HF_DATASETS_CACHE="$profile_cache/huggingface/datasets" \
XDG_CACHE_HOME="$profile_cache/xdg" \
TMPDIR="$profile_cache/tmp" \
NVARC_UNSLOTH_TEMP="$profile_cache/unsloth_offload" \
"$runtime/venv/bin/python" -u "$repo/scripts/run_nvarc_notebook_local.py" \
  --notebook "$timing_notebook" \
  --extract-dir "$profile_extract" \
  --data-path "$panel" \
  --task-ids 8e5c0c38 \
  --max-tasks 1 \
  --model-path "$model" \
  --output-dir "$profile_root" \
  --no-score \
  --end-seconds 1800
profile_status=$?
set -e
profile_finished=$(date +%s.%N)

summary_path="$profile_root/summary.json"
summary_valid=0
if python3 - "$summary_path" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
try:
    summary = json.loads(path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    print(f"runner summary unavailable: {exc}", file=sys.stderr)
    raise SystemExit(1)
valid = (
    summary.get("run_valid") is True
    and not summary.get("runtime_errors")
    and not summary.get("fallback_result_keys")
    and len(summary.get("result_keys", [])) == len(summary.get("expected_result_keys", []))
    and summary.get("label_safety", {}).get("solutions_file_opened") is False
)
if not valid:
    print("runner summary failed required no-score/full-coverage gates", file=sys.stderr)
    raise SystemExit(1)
PY
then
  summary_valid=1
fi
completion_status=1
if [[ "$profile_status" == "0" && "$summary_valid" == "1" ]]; then
  completion_status=0
fi

python3 - "$controller_output" "$profile_started" "$profile_finished" "$profile_status" "$unit" "$gpu_index" "$profile_root" "$summary_path" "$summary_valid" "$completion_status" <<'PY'
import json
from pathlib import Path
import sys
import tempfile

output = Path(sys.argv[1]).resolve()
payload = {
    "schema": "nvarc-stage-profile-controller-v1",
    "status": "completed" if sys.argv[10] == "0" else "failed",
    "installer_unit": sys.argv[5],
    "gpu_index": int(sys.argv[6]),
    "profile_root": sys.argv[7],
    "profile_started_unix": float(sys.argv[2]),
    "profile_finished_unix": float(sys.argv[3]),
    "profile_wall_seconds": float(sys.argv[3]) - float(sys.argv[2]),
    "profile_exit_code": int(sys.argv[4]),
    "completion_status": int(sys.argv[10]),
    "runner_summary_path": sys.argv[8],
    "completion_coverage_valid": sys.argv[9] == "1",
    "model_inference_attempted": True,
    "no_score": True,
    "label_safe": True,
    "startup_inclusive_process_wall": True,
}
output.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
    temporary = Path(handle.name)
temporary.replace(output)
print(json.dumps(payload, sort_keys=True))
PY
exit "$completion_status"
