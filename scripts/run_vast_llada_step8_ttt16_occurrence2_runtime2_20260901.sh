#!/usr/bin/env bash
set -Eeuo pipefail

readonly bundle=${VAST_GATE_BUNDLE:?VAST_GATE_BUNDLE is required}
readonly root=${VAST_GATE_ROOT:?VAST_GATE_ROOT is required}
readonly plan=$bundle/docs/experiments/architects_llada_step8_ttt16_occurrence2_runtime2_vast_l4_plan_20260901.json
readonly challenges=$bundle/data/arc-agi-1-5_eval_set_100_hard_challenges.json
readonly runner=$bundle/scripts/run_architects_llada_ttt_curve.py
readonly model=/workspace/models/Fraser__LLaDA-8B-Recursive-ARC
readonly adapter=/workspace/adapters/nvarc-v2-seed20260901-step8
readonly model_url=https://huggingface.co/Fraser/LLaDA-8B-Recursive-ARC/resolve/f98df9dd700c4b8141d693b37359bb773fde4d75/model.safetensors
readonly model_bytes=13960604928
readonly model_sha=1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0
telemetry_pid=
completed=false

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  [[ -z "$telemetry_pid" ]] || kill -TERM "$telemetry_pid" 2>/dev/null || true
  if [[ "$completed" != true ]]; then
    printf '%s\n' "$rc" >"$root/TERMINAL.rc" 2>/dev/null || true
    printf 'failed_at=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
    (cd "$root" && find . -type f ! -name PARTIAL_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >PARTIAL_SHA256SUMS) 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM

[[ ! -e "$root" ]]
mkdir -p "$root" "$model" "$adapter"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$plan" && -s "$challenges" && -s "$runner" ]]
cp "$plan" "$root/plan.json"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader >"$root/GPU_BEFORE.csv"
grep -q 'NVIDIA L4' "$root/GPU_BEFORE.csv"
[[ "$(wc -l <"$root/GPU_BEFORE.csv")" == 1 ]]

python3 - "$bundle" "$root/LABEL_SAFETY.json" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
matches = sorted(
    str(path.relative_to(root))
    for path in root.rglob("*")
    if path.is_file()
    and ("solution" in path.name.lower() or path.name in {"answers.json", "labels.json"})
)
payload = {
    "generation_root": str(root),
    "solution_like_file_count": len(matches),
    "solution_like_files": matches,
    "query_labels_available_to_generation": False,
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
if matches:
    raise SystemExit(f"forbidden solution-like files: {matches}")
PY

say "installing exact LLaDA runtime"
python3 -m pip install --no-cache-dir \
  transformers==4.57.0 peft==0.20.0 bitsandbytes==0.48.1 \
  safetensors==0.8.0 accelerate==1.14.0 huggingface_hub==0.36.0 \
  >"$root/pip-install.log" 2>&1
python3 - <<'PY' >"$root/runtime_versions.txt"
import importlib.metadata as metadata
import sys
import torch

print("python", ".".join(map(str, sys.version_info[:3])))
print("torch", torch.__version__)
for package in ("transformers", "peft", "bitsandbytes", "safetensors", "accelerate"):
    print(package, metadata.version(package))
PY

say "staging exact model and persistent adapter"
cp "$bundle/model/"* "$model/"
cp "$bundle/adapter/adapter_model.safetensors" "$adapter/adapter_model.safetensors"
cp "$bundle/adapter/adapter_config.json" "$adapter/adapter_config.json"
if [[ ! -f "$model/model.safetensors" ]] \
    || [[ "$(stat -c %s "$model/model.safetensors" 2>/dev/null || true)" != "$model_bytes" ]] \
    || [[ "$(sha256sum "$model/model.safetensors" 2>/dev/null | awk '{print $1}')" != "$model_sha" ]]; then
  curl --fail --location --retry 8 --retry-delay 5 --continue-at - \
    --output "$model/model.safetensors.part" "$model_url" >"$root/model-download.log" 2>&1
  [[ "$(stat -c %s "$model/model.safetensors.part")" == "$model_bytes" ]]
  printf '%s  %s\n' "$model_sha" "$model/model.safetensors.part" | sha256sum -c -
  mv "$model/model.safetensors.part" "$model/model.safetensors"
fi
printf '%s  %s\n' "$model_sha" "$model/model.safetensors" | sha256sum -c -
printf '%s  %s\n' aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a "$adapter/adapter_model.safetensors" | sha256sum -c -
printf '%s  %s\n' 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 "$adapter/adapter_config.json" | sha256sum -c -

(while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits; sleep 5; done) >"$root/GPU_TELEMETRY.csv" &
telemetry_pid=$!

say "running exact two-task actual-L4 TTT16 gate"
set +e
timeout --signal=TERM --kill-after=60 2700 env PYTHONPATH="$bundle" \
  python3 -u "$runner" --plan "$plan" --challenges "$challenges" \
  --model "$model" --initial-adapter "$adapter" --output-dir "$root/run" \
  2>&1 | tee "$root/run.log"
runner_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$runner_rc" >"$root/TERMINAL.rc"
[[ "$runner_rc" == 0 && -f "$root/run/COMPLETE" && -s "$root/run/run.json" ]]
kill -TERM "$telemetry_pid" 2>/dev/null || true
wait "$telemetry_pid" 2>/dev/null || true
telemetry_pid=
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader >"$root/GPU_AFTER.csv"
touch "$root/GENERATION_COMPLETE"
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
completed=true
say "actual-L4 LLaDA gate complete"
