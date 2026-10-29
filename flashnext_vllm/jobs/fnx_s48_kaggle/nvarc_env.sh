#!/bin/bash
# NVARC's runtime for the NVARC + FN rehearsal (rehearse_r64.py): on Kaggle the entry's NVARC cells run on the pinned
# Python 3.11 image with the utility sorokin/pip-install-unsloth-flash-patch on sys.path; an arc2-jobs box has Python
# 3.12, so this builds the same packages as the NVARC sweep box does (jobs/nvarc_sweep/run_nvarc.sh: torch 2.8 cu128,
# unsloth 2025.9.7 / unsloth_zoo 2025.9.9 resolved as of 2025-09-25, transformers 4.55.4, flash-attn 2.8.2, the
# utility's qwen3.py patch), then ipykernel pinned to that venv's own versions, registered as Jupyter kernel
# "nvarc311" under $JUPYTER_PREFIX for nbconvert, and the NVARC 4B checkpoint from its Hugging Face mirror at a pinned
# commit, each shard checked against the Kaggle model's sha256, into $NVARC_MODEL_DIR (the Kaggle model's path under
# the rehearsal root).
set -uo pipefail
J=/kaggle/input/job
VENV=/tmp/nvarc_venv311
PY=$VENV/bin/python
FLASH=https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.3.14/flash_attn-2.8.2+cu128torch2.8-cp311-cp311-linux_x86_64.whl
python3 -m uv --version >/dev/null 2>&1 || python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv
UV="python3 -m uv"
if [ ! -x "$PY" ]; then
  $UV venv --seed --python 3.11 "$VENV" || exit 2
  $UV pip install --python "$PY" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 || exit 2
  printf 'torch==2.8.0\ntorchvision==0.23.0\n' > /tmp/nvarc_constraints.txt
  $UV pip install --python "$PY" -c /tmp/nvarc_constraints.txt --exclude-newer 2025-09-25 \
      unsloth==2025.9.7 unsloth_zoo==2025.9.9 transformers==4.55.4 numpy==2.2.6 matplotlib==3.10.6 scikit-learn==1.7.2 || exit 2
  $UV pip install --python "$PY" --no-deps "$FLASH" || exit 2
  SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  patch --binary "$SITE/unsloth/models/qwen3.py" "$J/qwen3.patch" || { echo "qwen3.patch did not apply"; exit 2; }
  "$PY" -m pip freeze > /tmp/nvarc_freeze.txt
  $UV pip install --python "$PY" -c /tmp/nvarc_freeze.txt ipykernel || exit 2
fi
"$PY" -m ipykernel install --prefix "$JUPYTER_PREFIX" --name nvarc311 --display-name "NVARC py3.11" || exit 2
"$PY" - <<'EOF' || exit 2
import flash_attn, torch, transformers, unsloth, ipykernel
print("nvarc311:", "torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__,
      "unsloth", unsloth.__version__, "flash_attn", flash_attn.__version__, "ipykernel", ipykernel.__version__)
assert transformers.__version__ == "4.55.4", transformers.__version__
EOF
"$PY" - <<'EOF' || exit 3
import hashlib, json, os
from pathlib import Path
from huggingface_hub import snapshot_download
dst = Path(os.environ["NVARC_MODEL_DIR"])
repo, rev = "Grusmannen97/qwen3_4b_grids15_sft139-transformers-bfloat16-v1", "a9d1ff829835a19afc633366f5ef50a5ea02a777"
snapshot_download(repo, revision=rev, local_dir=str(dst))
want = json.loads(Path("/kaggle/input/job/model_sha256.json").read_text())
if not want:
    raise SystemExit("model_sha256.json is empty: refusing an unverified checkpoint")
for name, sha in want.items():
    h = hashlib.sha256()
    with open(dst / name, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise SystemExit(f"{name}: sha256 {h.hexdigest()} != Kaggle model's {sha}")
for p in dst.glob(".cache"):
    import shutil
    shutil.rmtree(p, ignore_errors=True)
print("model verified against the Kaggle checksums:", sorted(want))
EOF
