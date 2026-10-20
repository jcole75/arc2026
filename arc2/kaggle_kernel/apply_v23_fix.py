"""Apply the v23 fix to arc2026.ipynb.

What v23 fixes vs v22 (the version that ran on Apr 28 at 12:04 and produced
the v21 dev fallback again):

  1. **Wheel install was a no-op.**  The `pip install /kaggle/input/.../*.whl`
     command in v22 emitted the literal glob to pip — pip doesn't expand
     wildcards.  v23 uses Python `glob.glob(recursive=True)` to find every
     wheel under `/kaggle/input/my-unsloth-wheels/` and passes them as
     explicit arguments.  Also falls back to scanning all of `/kaggle/input/`
     so a renamed mount doesn't kill the install silently.

  2. **No-internet numpy fix.**  The `my-unsloth-wheels` dataset already
     ships `numpy-2.4.3-cp312...whl`.  v22 tried `pip install -U numpy>=2.3`
     against PyPI, which failed because internet is disabled.  v23 just lets
     the bundled numpy wheel install along with the rest, no upgrade step
     needed.

  3. **Explicit unsloth-import diagnostic.**  Adds `import unsloth` to the
     diag cell so we know up-front whether the install succeeded; if it
     didn't, the [v23] log line tells us why before starter.py crashes.

  4. **Print /kaggle/input/ tree.**  Diag cell now prints the actual mount
     paths so any future path mismatch is loud.

Usage:
    python3 arc2/kaggle_kernel/apply_v23_fix.py
"""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "arc2026.ipynb"

V23_INSTALL_CELL = """\
# v23: install bundled wheels from my-unsloth-wheels via Python glob
#      (v22's `!pip install /path/*.whl` got the glob literally and silently
#       installed nothing — see arc2/kaggle_kernel/out_v22 log).
import glob, subprocess, sys, os

ROOTS = [
    "/kaggle/input/my-unsloth-wheels",
    "/kaggle/input",  # fallback: any dataset that ships wheels
]
wheels = []
for root in ROOTS:
    if os.path.isdir(root):
        wheels = sorted(glob.glob(os.path.join(root, "**", "*.whl"), recursive=True))
        if wheels:
            print(f"[v23] using wheels from {root}: {len(wheels)} files")
            break
if not wheels:
    raise RuntimeError(
        "[v23] no .whl files found under /kaggle/input/* — "
        "is the my-unsloth-wheels dataset actually attached to this kernel?"
    )

# Install all wheels in one call (faster, lets pip resolve order).
# Use --no-deps because the dataset bundles all needed deps explicitly,
# and we don't want pip to try PyPI for anything (internet disabled).
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", *wheels]
)
print(f"[v23] installed {len(wheels)} wheels")

# Tensorflow is preinstalled in Kaggle's image and conflicts with unsloth's
# typing_extensions / packaging — drop it like the original NVARC notebook did.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tensorflow"], check=False)
"""

V23_DIAG_CELL = """\
# v23: diagnostic — print versions, GPU, and confirm unsloth/transformers import.
import os, sys, numpy
print(f"[v23] python={sys.version.split()[0]}  numpy={numpy.__version__}")
try:
    import torch
    print(f"[v23] torch={torch.__version__}  cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"[v23]   cuda:{i} = {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1e9:.1f}GB")
        if torch.cuda.get_device_properties(0).major < 7:
            print("[v23] *** WARNING: GPU compute capability < 7.0 — unsloth/transformers WILL fail.")
except Exception as e:
    print(f"[v23] torch import failed: {type(e).__name__}: {e}")
try:
    import scipy
    print(f"[v23] scipy={scipy.__version__}")
except Exception as e:
    print(f"[v23] scipy import failed: {type(e).__name__}: {e}")
try:
    import unsloth
    print(f"[v23] unsloth={unsloth.__version__}  -- install OK")
except Exception as e:
    print(f"[v23] *** unsloth import failed: {type(e).__name__}: {e}")
try:
    from transformers import AutoModelForCausalLM
    print(f"[v23] transformers AutoModelForCausalLM import OK")
except Exception as e:
    print(f"[v23] *** transformers import failed: {type(e).__name__}: {e}")

# Print mount tree so any future path-mismatch is obvious in the log.
print("[v23] /kaggle/input/ tree (top 2 levels):")
for top in sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []:
    print(f"[v23]   /kaggle/input/{top}")
    sub = f"/kaggle/input/{top}"
    if os.path.isdir(sub):
        try:
            for child in sorted(os.listdir(sub))[:6]:
                print(f"[v23]     {child}")
        except PermissionError:
            pass
"""


def main() -> None:
    nb = json.loads(NB_PATH.read_text())
    cells = nb["cells"]

    # 1) Replace the v22 install cell.
    install_idx = None
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "my-unsloth-wheels" in src and ("v22:" in src or "v23:" in src or "v15:" in src or "v21:" in src):
            install_idx = i
            break
    if install_idx is None:
        raise SystemExit("ERROR: couldn't locate the unsloth-install cell")

    cur = "".join(cells[install_idx].get("source", []))
    if "v23:" in cur and "glob.glob" in cur:
        print(f"[skip] cell {install_idx} already at v23")
    else:
        cells[install_idx]["source"] = V23_INSTALL_CELL.splitlines(keepends=True)
        cells[install_idx]["outputs"] = []
        cells[install_idx]["execution_count"] = None
        print(f"[patch] cell {install_idx}: install bumped to v23 (Python glob, no PyPI)")

    # 2) Replace the v22 diag cell with v23.
    diag_idx = install_idx + 1
    if diag_idx < len(cells):
        existing = "".join(cells[diag_idx].get("source", []))
        if "[v23] python=" in existing:
            print(f"[skip] cell {diag_idx} diag already v23")
        elif "[v22] python=" in existing or "[v23]" in existing:
            cells[diag_idx]["source"] = V23_DIAG_CELL.splitlines(keepends=True)
            cells[diag_idx]["outputs"] = []
            cells[diag_idx]["execution_count"] = None
            print(f"[patch] cell {diag_idx}: diag bumped to v23")
        else:
            # No prior diag cell — insert.
            diag_cell = {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": V23_DIAG_CELL.splitlines(keepends=True),
            }
            cells.insert(diag_idx, diag_cell)
            print(f"[insert] new diag cell at index {diag_idx}")

    NB_PATH.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {NB_PATH}")


if __name__ == "__main__":
    main()
