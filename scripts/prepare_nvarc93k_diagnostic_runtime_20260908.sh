#!/usr/bin/env bash
set -Eeuo pipefail

# Build a newly reconstructed NVARC profile on ext4. This is deliberately a
# diagnostic profile, not a claim that the missing 2026-09-01 environment has
# been recovered. The script is inert unless --execute is supplied.

repo=/home/jcole75/arc2026
runtime_root="$repo/work/runtime/nvarc93k-kaggle2025-py311"
python311=$(readlink -f /home/jcole75/.local/bin/python3.11)
model_root=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
notebook="$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
runner="$repo/scripts/run_nvarc_notebook_local.py"
execute=0
allow_unpatched=0
qwen3_source=
qwen3_patch=
flash_attn_wheel=
allow_flash_source_build=0

usage() {
  cat <<'EOF'
Usage: prepare_nvarc93k_diagnostic_runtime_20260908.sh [options]

Options:
  --execute                 Create the venv and install the pinned diagnostic stack.
  --allow-unpatched         Permit a newly reconstructed profile without the missing
                            historical Unsloth Qwen3 source patch.
  --qwen3-source PATH       Copy an explicitly supplied patched qwen3.py into the
                            venv and record its hash. Never invents a patch.
  --qwen3-patch PATH        Apply an explicitly supplied qwen3.patch atomically to
                            the installed Unsloth qwen3.py and record both hashes.
  --flash-attn-wheel PATH   Install an explicit Flash-Attention wheel with --no-deps.
                            This is required by default because official v2.8.2 has
                            no Torch 2.8 cp311 wheel.
  --allow-flash-source-build
                            Explicitly permit a constrained Flash-Attention source
                            build when no wheel path is supplied.
  --runtime-root PATH       Override the ext4 runtime target.
  --help                    Show this help.

Without --execute the script only prints the planned target and package pins.
EOF
}

while (($#)); do
  case "$1" in
    --execute) execute=1; shift ;;
    --allow-unpatched) allow_unpatched=1; shift ;;
    --qwen3-source)
      qwen3_source="$2"
      [[ -n "$qwen3_source" ]] || { echo "missing path after --qwen3-source" >&2; exit 2; }
      shift 2
      ;;
    --qwen3-patch)
      qwen3_patch="$2"
      [[ -n "$qwen3_patch" ]] || { echo "missing path after --qwen3-patch" >&2; exit 2; }
      shift 2
      ;;
    --flash-attn-wheel)
      flash_attn_wheel="$2"
      [[ -n "$flash_attn_wheel" ]] || { echo "missing path after --flash-attn-wheel" >&2; exit 2; }
      shift 2
      ;;
    --allow-flash-source-build) allow_flash_source_build=1; shift ;;
    --runtime-root)
      runtime_root="$2"
      [[ -n "$runtime_root" ]] || { echo "missing path after --runtime-root" >&2; exit 2; }
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

readonly torch_pin='torch==2.8.0+cu128'
readonly transformers_pin='transformers==4.55.4'
readonly trl_pin='trl==0.22.2'
readonly peft_pin='peft==0.17.1'
readonly unsloth_pin='unsloth==2025.9.7'
readonly unsloth_zoo_pin='unsloth-zoo==2025.9.9'
readonly flash_attn_pin='flash-attn==2.8.2'
readonly einops_pin='einops==0.8.1'
readonly torchao_pin='torchao==0.13.0'
readonly triton_pin='triton==3.4.0'
readonly numpy_pin='numpy==2.2.6'
readonly matplotlib_pin='matplotlib==3.10.6'
readonly scikit_learn_pin='scikit-learn==1.7.2'
readonly third_party_flash_attn_url='https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.3.14/flash_attn-2.8.2+cu128torch2.8-cp311-cp311-linux_x86_64.whl'

if [[ "$execute" == 0 ]]; then
  cat <<EOF
profile_kind=newly-reconstructed-nvarc-diagnostic
runtime_root=$runtime_root
python311=$python311
model_root=$model_root
notebook=$notebook
runner=$runner
pins:
  $torch_pin
  $transformers_pin
  $trl_pin
  $peft_pin
  $unsloth_pin
  $unsloth_zoo_pin
  $flash_attn_pin
  $einops_pin
  $torchao_pin
  $triton_pin
  $numpy_pin
  $matplotlib_pin
  $scikit_learn_pin
qwen3_patch=explicit source or patch only; no patch is synthesized
flash_attn=explicit wheel required by default; official Dao-AILab v2.8.2 has no torch2.8 cp311 wheel
third_party_flash_attn_example=$third_party_flash_attn_url
EOF
  exit 0
fi

if [[ ! -x "$python311" ]]; then
  echo "missing Python 3.11.13 executable: $python311" >&2
  exit 1
fi
if [[ ! -d "$repo/work" || ! -w "$repo/work" ]]; then
  echo "runtime target parent is not writable: $repo/work" >&2
  exit 1
fi
if [[ -e "$runtime_root/venv" ]]; then
  echo "refusing to overwrite existing venv: $runtime_root/venv" >&2
  exit 1
fi
if [[ -n "$qwen3_source" && -n "$qwen3_patch" ]]; then
  echo "--qwen3-source and --qwen3-patch are mutually exclusive" >&2
  exit 2
fi
if [[ -z "$qwen3_source" && -z "$qwen3_patch" && "$allow_unpatched" != 1 ]]; then
  echo "historical qwen3 patch is unavailable; pass --qwen3-source, --qwen3-patch, or explicit --allow-unpatched" >&2
  exit 2
fi
if [[ -n "$qwen3_source" && ! -f "$qwen3_source" ]]; then
  echo "missing explicit qwen3 source: $qwen3_source" >&2
  exit 1
fi
if [[ -n "$qwen3_patch" && ! -f "$qwen3_patch" ]]; then
  echo "missing explicit qwen3 patch: $qwen3_patch" >&2
  exit 1
fi
if [[ -n "$flash_attn_wheel" && ! -f "$flash_attn_wheel" ]]; then
  echo "missing explicit Flash-Attention wheel: $flash_attn_wheel" >&2
  exit 1
fi
if [[ -z "$flash_attn_wheel" && "$allow_flash_source_build" != 1 ]]; then
  echo "no official Dao-AILab Flash-Attention 2.8.2 torch2.8 cp311 wheel exists; pass --flash-attn-wheel PATH or explicit --allow-flash-source-build" >&2
  exit 2
fi

mkdir -p "$runtime_root"
provenance="$runtime_root/provenance"
mkdir -p "$provenance"
constraints="$provenance/diagnostic-constraints.txt"
cat >"$constraints" <<EOF
$torch_pin
$transformers_pin
$trl_pin
$peft_pin
$unsloth_pin
$unsloth_zoo_pin
$flash_attn_pin
$einops_pin
$torchao_pin
$triton_pin
$numpy_pin
$matplotlib_pin
$scikit_learn_pin
EOF
"$python311" -m venv "$runtime_root/venv"
venv_python="$runtime_root/venv/bin/python"

# Network installation is intentional for this newly reconstructed profile.
# No model or ARC data is downloaded by this script.
"$venv_python" -m pip install --upgrade pip setuptools wheel
"$venv_python" -m pip install \
  -c "$constraints" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  "$torch_pin"
"$venv_python" -m pip install \
  -c "$constraints" \
  --index-url https://pypi.org/simple \
  --upgrade-strategy only-if-needed \
  "$triton_pin" "$transformers_pin" "$trl_pin" "$peft_pin" \
  "$unsloth_pin" "$unsloth_zoo_pin" \
  "$einops_pin" \
  "$torchao_pin" \
  "$numpy_pin" "$matplotlib_pin" "$scikit_learn_pin"

flash_attn_source=wheel
flash_attn_wheel_sha=
if [[ -n "$flash_attn_wheel" ]]; then
  flash_attn_wheel_sha=$(sha256sum "$flash_attn_wheel" | awk '{print $1}')
  "$venv_python" -m pip install \
    -c "$constraints" \
    --no-deps --no-build-isolation \
    "$flash_attn_wheel"
else
  flash_attn_source=source-build
  "$venv_python" -m pip install \
    -c "$constraints" \
    --index-url https://pypi.org/simple \
    --no-build-isolation \
    "$flash_attn_pin"
fi

site_packages="$("$venv_python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' \
  "$torch_pin" "$transformers_pin" "$trl_pin" "$peft_pin" \
  "$unsloth_pin" "$unsloth_zoo_pin" "$flash_attn_pin" "$triton_pin" \
  "$einops_pin" \
  "$torchao_pin" \
  "$numpy_pin" "$matplotlib_pin" "$scikit_learn_pin" \
  >"$provenance/diagnostic-requirements.txt"

"$venv_python" - "$constraints" <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys

expected = {
    "torch": "2.8.0+cu128",
    "transformers": "4.55.4",
    "trl": "0.22.2",
    "peft": "0.17.1",
    "unsloth": "2025.9.7",
    "unsloth-zoo": "2025.9.9",
    "flash-attn": "2.8.2",
    "einops": "0.8.1",
    "torchao": "0.13.0",
    "triton": "3.4.0",
    "numpy": "2.2.6",
    "matplotlib": "3.10.6",
    "scikit-learn": "1.7.2",
}
actual = {}
for name in expected:
    try:
        actual[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        actual[name] = None
mismatches = {}
for name, expected_version in expected.items():
    observed = actual[name]
    if name == "flash-attn" and observed is not None:
        # Some explicitly supplied wheels carry a local build suffix, for
        # example 2.8.2+cu128torch2.8. Keep that full value in the manifest
        # while checking the public Flash-Attention release version.
        observed_public = observed.split("+", 1)[0]
        if observed_public != expected_version:
            mismatches[name] = {"expected_public": expected_version, "actual": observed}
    elif observed != expected_version:
        mismatches[name] = {"expected": expected_version, "actual": observed}
print({"constraints": str(Path(sys.argv[1])), "versions": actual, "mismatches": mismatches})
if mismatches:
    raise SystemExit("core package pin verification failed")
PY
"$venv_python" -m pip freeze >"$provenance/pip-freeze.txt"
"$venv_python" -m pip check | tee "$provenance/pip-check.txt"

qwen3_patch_status=unpatched-explicit-diagnostic
qwen3_sha=
qwen3_patch_sha=
qwen3_patch_apply_sha=
if [[ -n "$qwen3_source" || -n "$qwen3_patch" ]]; then
  target="$site_packages/unsloth/models/qwen3.py"
  [[ -f "$target" ]] || { echo "installed Unsloth qwen3.py missing: $target" >&2; exit 1; }
  cp -- "$target" "$provenance/qwen3.original.py"
  if [[ -n "$qwen3_source" ]]; then
    cp -- "$qwen3_source" "$provenance/qwen3.source.py"
    cp -- "$qwen3_source" "$provenance/qwen3.candidate.py"
    qwen3_patch_status=explicit-source-copy
  else
    qwen3_patch_sha=$(sha256sum "$qwen3_patch" | awk '{print $1}')
    cp -- "$qwen3_patch" "$provenance/qwen3.patch"
    cp -- "$target" "$provenance/qwen3.candidate.py"
    # The recovered Kaggle patch is byte-exact historical evidence and uses
    # CRLF. Apply a newline-normalized copy when the installed wheel has the
    # usual LF source files; preserve the exact patch separately.
    "$venv_python" - "$target" "$provenance/qwen3.patch" "$provenance/qwen3.patch.apply" <<'PY'
from pathlib import Path
import sys

target = Path(sys.argv[1]).read_bytes()
patch = Path(sys.argv[2]).read_bytes()
if target.count(b"\r\n") > target.count(b"\n") // 2:
    application = patch
else:
    application = patch.replace(b"\r\n", b"\n")
Path(sys.argv[3]).write_bytes(application)
PY
    qwen3_patch_apply_sha=$(sha256sum "$provenance/qwen3.patch.apply" | awk '{print $1}')
    if ! patch --binary --forward --batch "$provenance/qwen3.candidate.py" "$provenance/qwen3.patch.apply"; then
      echo "explicit qwen3 patch failed; installed target was left unchanged" >&2
      exit 1
    fi
    qwen3_patch_status=explicit-patch-application
  fi
  mv --force "$provenance/qwen3.candidate.py" "$target"
  qwen3_sha=$(sha256sum "$target" | awk '{print $1}')
else
  qwen3_sha=$(sha256sum "$site_packages/unsloth/models/qwen3.py" | awk '{print $1}')
fi

constraints_sha=$(sha256sum "$constraints" | awk '{print $1}')
"$venv_python" - "$runtime_root" "$site_packages" "$qwen3_patch_status" "$qwen3_sha" "$qwen3_patch_sha" "$qwen3_patch_apply_sha" "$constraints_sha" "$flash_attn_source" "$flash_attn_wheel_sha" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
import time

runtime_root = Path(sys.argv[1])
site_packages = Path(sys.argv[2])
qwen3_patch_status = sys.argv[3]
qwen3_sha = sys.argv[4]
qwen3_patch_sha = sys.argv[5] or None
qwen3_patch_apply_sha = sys.argv[6] or None
constraints_sha = sys.argv[7]
flash_attn_source = sys.argv[8]
flash_attn_wheel_sha = sys.argv[9] or None
names = {
    "torch": "torch", "transformers": "transformers", "trl": "trl",
    "peft": "peft", "unsloth": "unsloth", "unsloth_zoo": "unsloth-zoo",
    "flash_attn": "flash-attn", "einops": "einops", "torchao": "torchao", "triton": "triton",
    "numpy": "numpy", "matplotlib": "matplotlib", "scikit_learn": "scikit-learn",
}
packages = {}
for logical, distribution in names.items():
    try:
        packages[logical] = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        packages[logical] = None
payload = {
    "schema": "nvarc-new-diagnostic-runtime-v1",
    "profile_kind": "newly-reconstructed-nvarc-diagnostic",
    "created_unix": time.time(),
    "python": sys.version,
    "python_version": platform.python_version(),
    "runtime_root": str(runtime_root),
    "site_packages": str(site_packages),
    "packages": packages,
    "qwen3_patch_status": qwen3_patch_status,
    "qwen3_source_sha256": qwen3_sha,
    "qwen3_patch_sha256": qwen3_patch_sha,
    "qwen3_patch_apply_sha256": qwen3_patch_apply_sha,
    "constraints_sha256": constraints_sha,
    "flash_attn_source": flash_attn_source,
    "flash_attn_wheel_sha256": flash_attn_wheel_sha,
    "historical_match": False,
    "historical_match_reason": "newly reconstructed profile; package and patch provenance must be compared separately",
    "gpu_launched": False,
    "model_loaded": False,
    "model_downloaded": False,
}
(runtime_root / "provenance/diagnostic-runtime-manifest.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(payload, sort_keys=True))
PY

echo "diagnostic runtime prepared at $runtime_root"
