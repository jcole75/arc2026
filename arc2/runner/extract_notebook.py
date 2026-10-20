"""Extract the 4 generated .py files from NVARC's submission notebook into
arc2/runner/, applying local path patches.

Source notebook (already pulled to /tmp/arc2_nb): NVARC's
sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue.

Patches (local vs Kaggle):
  /kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1
    → arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1
  /kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json
    → arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_challenges.json
  /kaggle/input/arc-prize-2025/arc-agi_evaluation_solutions.json
    → arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_solutions.json
  /kaggle/input/arc-prize-2025/arc-agi_test_challenges.json
    → arc2/data/_kaggle_input/arc-prize-2025/arc-agi_test_challenges.json
  /kaggle/inference_outputs
    → arc2/data/_kaggle_inference_outputs
  /kaggle/worker{rank-1}  (single-GPU mode never blocks on others)
    → /tmp/arc2_worker{rank-1}

Run:  python3 -m arc2.runner.extract_notebook
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NOTEBOOK = Path("/tmp/arc2_nb/arc2-qwen3-unsloth-flash-lora-batch4-queue.ipynb")
OUT_DIR = Path(__file__).resolve().parent
ARC2_ROOT = OUT_DIR.parent

PATCHES = [
    ("/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
     str(ARC2_ROOT / "data" / "models" / "qwen3_4b_grids15_sft139" / "transformers" / "bfloat16" / "1")),
    ("/kaggle/input/arc-prize-2025",
     str(ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025")),
    ("/kaggle/inference_outputs",
     str(ARC2_ROOT / "data" / "_kaggle_inference_outputs")),
    ("/kaggle/worker",
     "/tmp/arc2_worker"),
]


def _filename_from_writefile(src: str) -> str | None:
    m = re.match(r"%%writefile\s+(\S+)\s*\n", src)
    return m.group(1) if m else None


def _apply_patches(src: str) -> str:
    for kaggle_path, local_path in PATCHES:
        src = src.replace(kaggle_path, local_path)
    return src


def main() -> None:
    if not NOTEBOOK.exists():
        raise FileNotFoundError(
            f"{NOTEBOOK} not found. Pull with: "
            "kaggle kernels pull sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue -p /tmp/arc2_nb"
        )
    nb = json.loads(NOTEBOOK.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    extracted = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell.get("source", []))
        fname = _filename_from_writefile(src)
        if not fname:
            continue
        body = src.split("\n", 1)[1]  # drop the %%writefile header
        body = _apply_patches(body)
        out = OUT_DIR / fname
        out.write_text(body)
        extracted.append((i, fname, len(body)))

    print(f"extracted into {OUT_DIR}:")
    for i, fname, n in extracted:
        print(f"  cell {i:>2}  →  {fname}  ({n} chars)")

    # Write a tiny shim so `python -m arc2.runner` works.
    init = OUT_DIR / "__init__.py"
    if not init.exists():
        init.write_text("")


if __name__ == "__main__":
    main()
