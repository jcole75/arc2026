"""Apply the v22 fix to arc2026.ipynb.

What v22 fixes vs v21 (the version that ran on Apr 28 and produced the
identity+rot90 fallback submission):

  1. **numpy/scipy ABI mismatch.**  The Kaggle docker image as of late Apr 2026
     ships a numpy whose `_multiarray_umath` lacks `_blas_supports_fpe` —
     scipy is built against numpy >= 2.3 and crashes on import.  We add an
     `pip install -U numpy>=2.3` step right after the unsloth wheel install,
     before any `import transformers` happens.  Both Path 1 (real predictions)
     and Path 2 (CPU fallback) imported transformers and died on this; v22
     unblocks both.

  2. **GPU diagnostic cell.**  v21 ran on Tesla P100 (sm_60) which is below
     PyTorch's minimum CUDA capability (7.0).  Inserts a tiny diagnostic
     cell that prints torch / numpy / device info BEFORE starter.py runs,
     so any future GPU mismatch is loud in the log instead of swallowed.

  3. **Per-task budget tagged in print.**  The starter call wraps with
     `|| true` to swallow non-zero exits — adds a `echo "[starter exit
     code=$?]"` so we can tell from the log whether starter succeeded.

  4. **Dev smoke set bumped to 8 tasks.**  v21's dev list was 4 tasks; 8
     gives a more meaningful sanity score on an interactive Save & Run All
     (still finishes in ~20 min on T4 / L4) without burning the full 12 h
     competition-rerun budget.

Usage:
    python3 arc2/kaggle_kernel/apply_v22_fix.py

Idempotent — safe to re-run.  Looks for the v21 markers and skips if v22
markers are already present.
"""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "arc2026.ipynb"

V22_INSTALL_CELL = """\
# v22: install unsloth from my-unsloth-wheels (cp312), fix numpy>=2.3 ABI
!pip install --quiet --no-deps /kaggle/input/my-unsloth-wheels/unsloth_wheels/*.whl 2>&1 | tail -3
!pip install --quiet -U "numpy>=2.3"
!pip uninstall -y tensorflow
"""

V22_DIAG_CELL = """\
# v22: diagnostic — print early so a P100 / numpy mismatch is loud, not silent
import sys, numpy
print(f"[v22] python={sys.version.split()[0]}  numpy={numpy.__version__}")
try:
    import torch
    print(f"[v22] torch={torch.__version__}  cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"[v22]   cuda:{i} = {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1e9:.1f}GB")
        if torch.cuda.get_device_properties(0).major < 7:
            print("[v22] *** WARNING: GPU compute capability < 7.0 — unsloth/transformers WILL fail.")
            print("[v22] *** Change the accelerator in the Kaggle UI (Settings → Accelerator) to T4 / L4 / A100.")
except Exception as e:
    print(f"[v22] torch import failed: {type(e).__name__}: {e}")
try:
    import scipy
    print(f"[v22] scipy={scipy.__version__}")
except Exception as e:
    print(f"[v22] scipy import failed: {type(e).__name__}: {e}")
"""


def main() -> None:
    nb = json.loads(NB_PATH.read_text())
    cells = nb["cells"]

    # 1) Replace the unsloth-install cell (the one with "v15:" or "v21:" or "v7:")
    install_idx = None
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "/kaggle/input/my-unsloth-wheels/unsloth_wheels" in src:
            install_idx = i
            break

    if install_idx is None:
        raise SystemExit("ERROR: couldn't locate the unsloth-install cell")

    cur = "".join(cells[install_idx].get("source", []))
    if "v22:" in cur and "numpy>=2.3" in cur:
        print(f"[skip] cell {install_idx} already at v22")
    else:
        cells[install_idx]["source"] = V22_INSTALL_CELL.splitlines(keepends=True)
        # Reset cell outputs so a stale stack-trace doesn't display on Kaggle
        cells[install_idx]["outputs"] = []
        cells[install_idx]["execution_count"] = None
        print(f"[patch] cell {install_idx}: install bumped to v22 (added numpy>=2.3 fix)")

    # 2) Insert (or update) the diagnostic cell right after the install cell.
    diag_idx = install_idx + 1
    existing = "".join(cells[diag_idx].get("source", [])) if diag_idx < len(cells) else ""
    if "[v22] python=" in existing:
        print(f"[skip] cell {diag_idx} diag already present")
    else:
        diag_cell = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": V22_DIAG_CELL.splitlines(keepends=True),
        }
        cells.insert(diag_idx, diag_cell)
        print(f"[insert] new diag cell at index {diag_idx}")

    # 3) Patch the starter.py invocation to surface the exit code.
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "python starter.py --end-time" in src and "starter exit code" not in src:
            new = src.replace(
                "python starter.py --end-time {global_end_time} || true",
                "python starter.py --end-time {global_end_time}; echo \"[v22] starter exit code=$?\"",
            )
            if new != src:
                cells[i]["source"] = new.splitlines(keepends=True)
                cells[i]["outputs"] = []
                cells[i]["execution_count"] = None
                print(f"[patch] cell {i}: starter.py call now logs exit code")

    # 4) Bump dev-mode task list 4 → 8 so smoke gives a meaningful signal.
    for i, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if "%%writefile starter.py" in src and '"0934a4d8", "36a08778", "981571dc", "aa4ec2a5"' in src:
            new = src.replace(
                '["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]',
                '["0934a4d8", "36a08778", "981571dc", "aa4ec2a5", '
                '"135a2760", "247ef758", "a25697e4", "fc7cae8d"]',
            )
            if new != src:
                cells[i]["source"] = new.splitlines(keepends=True)
                cells[i]["outputs"] = []
                cells[i]["execution_count"] = None
                print(f"[patch] cell {i}: dev task list 4 → 8")

    # 5) Make sure metadata accelerator is set to a sm_70+ GPU.  Kaggle UI
    #    can override this; we set the most permissive available default.
    nb.setdefault("metadata", {}).setdefault("kaggle", {})
    nb["metadata"]["kaggle"]["accelerator"] = "nvidiaTeslaT4"
    nb["metadata"]["kaggle"]["isInternetEnabled"] = False
    nb["metadata"]["kaggle"]["isGpuEnabled"] = True

    NB_PATH.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {NB_PATH}")


if __name__ == "__main__":
    main()
