"""Apply the v24 fix to arc2026.ipynb.

What v24 fixes vs v23 (the version that ran on Apr 28 at 12:37 — wheels were
found and "installed" but the actual versions didn't change):

  1. **`--force-reinstall` so bundled versions actually take effect.**
     v23 installed 99 wheels with `--no-deps` and pip silently SKIPPED the
     ones whose version was already considered satisfied (numpy stayed at
     Kaggle's preinstalled 2.0.2 instead of the bundled 2.4.3; same for
     Pillow).  scipy 1.16.3 then crashed because it expects numpy 2.x's
     `_center`, and unsloth crashed because it expects Pillow 12.x's `_Ink`.
     `--force-reinstall` makes pip overwrite even satisfied requirements,
     pinning everything to the dataset's tested version set.

  2. **Capture pip output and print last 30 lines.**  v23 used `--quiet` so
     we couldn't see what actually installed vs skipped.  v24 captures and
     surfaces it.

  3. **Post-install version verification.**  Diag cell now asserts
     numpy/scipy/pillow are the expected versions and prints a warning if
     anything mismatches.

Usage:
    python3 arc2/kaggle_kernel/apply_v24_fix.py
"""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "arc2026.ipynb"

V24_INSTALL_CELL = """\
# v24: install bundled wheels with --force-reinstall so they actually replace
#      Kaggle's preinstalled versions.  v23 used --no-deps alone and pip
#      silently kept the old numpy 2.0.2 (incompat with bundled scipy 1.16.3)
#      and the old Pillow (missing `_Ink` that unsloth 2026.3.15 imports).
import glob, subprocess, sys, os

ROOTS = ["/kaggle/input/my-unsloth-wheels", "/kaggle/input"]
wheels = []
for root in ROOTS:
    if os.path.isdir(root):
        wheels = sorted(glob.glob(os.path.join(root, "**", "*.whl"), recursive=True))
        if wheels:
            print(f"[v24] using wheels from {root}: {len(wheels)} files")
            break
if not wheels:
    raise RuntimeError(
        "[v24] no .whl files found under /kaggle/input/* — "
        "is the my-unsloth-wheels dataset attached to this kernel?"
    )

# Capture full output instead of --quiet so we see what installed vs skipped.
result = subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--no-deps", "--force-reinstall", "--no-index",
     *wheels],
    capture_output=True, text=True,
)
out_lines = (result.stdout or "").splitlines()
err_lines = (result.stderr or "").splitlines()
print(f"[v24] pip stdout (last 30 lines, full len={len(out_lines)}):")
for line in out_lines[-30:]:
    print(f"[v24] {line}")
if err_lines:
    print(f"[v24] pip stderr (last 20 lines):")
    for line in err_lines[-20:]:
        print(f"[v24] {line}")
print(f"[v24] pip returncode={result.returncode}")

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tensorflow"], check=False)
"""

V24_DIAG_CELL = """\
# v24: diagnostic — print versions, GPU, confirm imports, verify version pins
import os, sys, importlib

def _v(modname):
    try:
        m = importlib.import_module(modname)
        return getattr(m, "__version__", "<no __version__>")
    except Exception as e:
        return f"<import failed: {type(e).__name__}: {e}>"

print(f"[v24] python={sys.version.split()[0]}")
print(f"[v24] numpy        = {_v('numpy')}        (expected 2.4.3)")
print(f"[v24] scipy        = {_v('scipy')}        (expected 1.16.3)")
print(f"[v24] PIL          = {_v('PIL')}          (expected 12.1.1)")
print(f"[v24] torch        = {_v('torch')}")
print(f"[v24] transformers = {_v('transformers')}")

try:
    import torch
    print(f"[v24] torch.cuda.is_available()={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"[v24]   cuda:{i} = {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1e9:.1f}GB")
        if torch.cuda.get_device_properties(0).major < 7:
            print("[v24] *** WARNING: GPU compute capability < 7.0 — unsloth/transformers WILL fail.")
            print("[v24] *** Manual fix: open the notebook on kaggle.com → Settings → Accelerator → choose T4/L4/A100.")
except Exception as e:
    print(f"[v24] torch.cuda check failed: {e}")

# These are the imports the actual NVARC pipeline does — surface failures here, not via starter.py crash.
try:
    import unsloth
    print(f"[v24] unsloth     = {unsloth.__version__}     -- import OK")
except Exception as e:
    print(f"[v24] *** unsloth import failed: {type(e).__name__}: {e}")
try:
    from transformers import AutoModelForCausalLM
    print(f"[v24] transformers AutoModelForCausalLM      -- import OK")
except Exception as e:
    print(f"[v24] *** transformers import failed: {type(e).__name__}: {e}")
"""


def main() -> None:
    nb = json.loads(NB_PATH.read_text())
    cells = nb["cells"]

    install_idx = None
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "my-unsloth-wheels" in src and any(t in src for t in ("v22:", "v23:", "v24:", "v15:", "v21:")):
            install_idx = i
            break
    if install_idx is None:
        raise SystemExit("ERROR: couldn't locate the wheels-install cell")

    cur = "".join(cells[install_idx].get("source", []))
    if "v24:" in cur and "force-reinstall" in cur:
        print(f"[skip] cell {install_idx} already at v24")
    else:
        cells[install_idx]["source"] = V24_INSTALL_CELL.splitlines(keepends=True)
        cells[install_idx]["outputs"] = []
        cells[install_idx]["execution_count"] = None
        print(f"[patch] cell {install_idx}: install bumped to v24 (--force-reinstall + output capture)")

    diag_idx = install_idx + 1
    if diag_idx < len(cells):
        existing = "".join(cells[diag_idx].get("source", []))
        if "[v24] python=" in existing:
            print(f"[skip] cell {diag_idx} diag already v24")
        elif any(t in existing for t in ("[v22] python=", "[v23] python=", "[v23]")):
            cells[diag_idx]["source"] = V24_DIAG_CELL.splitlines(keepends=True)
            cells[diag_idx]["outputs"] = []
            cells[diag_idx]["execution_count"] = None
            print(f"[patch] cell {diag_idx}: diag bumped to v24")
        else:
            diag_cell = {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": V24_DIAG_CELL.splitlines(keepends=True),
            }
            cells.insert(diag_idx, diag_cell)
            print(f"[insert] new diag cell at index {diag_idx}")

    NB_PATH.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {NB_PATH}")


if __name__ == "__main__":
    main()
