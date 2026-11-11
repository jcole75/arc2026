"""Build the hybrid Kaggle notebook = JC's docker shell + our arc_solver.py.

Why hybrid:
  - JC's docker_image pin + kernel_source mechanism is what reliably brings
    unsloth, numpy 2.2.6, torch 2.10, etc. into the kernel without any pip
    fight (we burned 3 pushes confirming this).
  - But JC's arc_solver.py adds bf16 nll, sdpa attn, fused adamw — all of
    which combined cost us 3.37pp on the 120-task local eval (29.11% vs
    32.48%). Speed isn't worth that cost.
  - So: keep JC's notebook structure (cells 1, 2, 7, 8) and dataSources
    metadata, swap in our `arc2/runner/arc_solver.py` and reset starter.py
    to the original NVARC nprocs=4 spawn (Kaggle rerun has 4× L4).

Output: arc2/kaggle_kernel_hybrid/arc2026_hybrid.ipynb

Usage:
    python3 -m arc2.kaggle_kernel_hybrid.build_notebook
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JC_NB = ROOT.parent / "kaggle_kernel_jc" / "arc2026_jc_baseline.ipynb"
RUNNER = ROOT.parent / "runner"
OUT_NB = ROOT / "arc2026_hybrid.ipynb"


def load_runner_file(name: str) -> str:
    return (RUNNER / name).read_text()


def revert_starter_to_kaggle(starter_src: str) -> str:
    """Our arc2/runner/starter.py is already the NVARC original (nprocs=4).
    Also swap the local eval path to the Kaggle competition slug — local
    `runner/starter.py` had been left pointing at the local data dir."""
    if "nprocs=4" not in starter_src:
        raise SystemExit(
            "starter.py does not have nprocs=4 — local_starter.py was likely copied."
        )
    starter_src = starter_src.replace(
        '"/home/son/GitHub/autoresearch-arena/arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_challenges.json"',
        '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"',
    )
    starter_src = starter_src.replace(
        '"/home/son/GitHub/autoresearch-arena/arc2/data/_kaggle_input/arc-prize-2025/arc-agi_test_challenges.json"',
        '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"',
    )
    return starter_src


def normalize_arc_solver_for_kaggle(src: str) -> str:
    """Our arc_solver.py was modified for 4090 single-GPU + LOCAL paths.

    Kaggle rerun is 4× L4 (each 23 GB ≈ 4090 24 GB), so our 4090 memory
    patches (target_modules without embed/lm_head, gradient_checkpointing on)
    are correct.

    But the model_name and inference_outputs paths must point back to
    Kaggle paths.
    """
    # Model path: anything pointing at our local model dir → Kaggle's mount path.
    src = re.sub(
        r'model_name\s*=\s*"[^"]*qwen3_4b_grids15_sft139[^"]*"',
        'model_name="/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1"',
        src,
    )
    # Output dir: anything ending in _kaggle_inference_outputs* → /kaggle/inference_outputs.
    src = re.sub(
        r'dir_outputs\s*=\s*"[^"]*"',
        'dir_outputs = "/kaggle/inference_outputs"',
        src,
    )
    # Eval/test paths: anything pointing at the LOCAL JSON → Kaggle competition slug.
    src = src.replace(
        '"/home/son/GitHub/autoresearch-arena/arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_challenges.json"',
        '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"',
    )
    src = src.replace(
        '"/home/son/GitHub/autoresearch-arena/arc2/data/_kaggle_input/arc-prize-2025/arc-agi_test_challenges.json"',
        '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"',
    )
    return src


def main() -> None:
    nb = json.loads(JC_NB.read_text())

    # Replace the 4 writefile cells with OUR sources (verbatim from arc2/runner/).
    sources_by_target = {
        "arc_loader.py": load_runner_file("arc_loader.py"),
        "arc_decoder.py": load_runner_file("arc_decoder.py"),
        "arc_solver.py": normalize_arc_solver_for_kaggle(load_runner_file("arc_solver.py")),
        "starter.py": revert_starter_to_kaggle(load_runner_file("starter.py")),
    }

    n_swapped = 0
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        m = re.match(r"%%writefile (\S+\.py)\n", src)
        if not m:
            continue
        fname = m.group(1)
        if fname not in sources_by_target:
            continue
        body = sources_by_target[fname]
        new_src = f"%%writefile {fname}\n{body}"
        c["source"] = new_src.splitlines(keepends=True)
        c["outputs"] = []
        c["execution_count"] = None
        n_swapped += 1
        print(f"[swap] {fname}: {len(body)} chars (writefile cell)")

    if n_swapped != 4:
        print(f"WARNING: expected to swap 4 writefile cells, swapped {n_swapped}")

    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {OUT_NB}")


if __name__ == "__main__":
    main()
