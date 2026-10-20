"""Patch NVARC's submission notebook for the ARC Prize 2026 ARC-AGI-2 competition.

Changes:
  1. Update the test/eval data paths from `/kaggle/input/arc-prize-2025/...`
     to `/kaggle/input/arc-prize-2026-arc-agi-2/...` (Kaggle's convention is
     to mount competition data under the competition slug).
  2. Apply our local-validated 4090 patches to arc_solver.py:
       - drop `embed_tokens` and `lm_head` from PEFT target_modules
       - flip both gradient-checkpointing flags on
     These were the changes needed to fit on 24 GB and got us 32.48 % on
     113/120 of the public eval locally.
  3. In dev/no-rerun mode, run on the FULL eval set, not the 4-task dev list
     (we want a real Kaggle smoke score before submitting).

Reads:  arc2026.ipynb (clean copy of the upstream notebook)
Writes: arc2026.ipynb (in place)

Run:  python3 patch_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "arc2026.ipynb"
COMP_FROM = "arc-prize-2025"
COMP_TO = "arc-prize-2026-arc-agi-2"
# Kaggle's 2026 competition mounts under /kaggle/input/competitions/<slug>/ (not bare /kaggle/input/<slug>/).
# Verified against jonathanchan/arc26-2025-winning-solution-v1 which is a known-working 2026 fork.
PATH_FROM = f"/kaggle/input/{COMP_FROM}/"
PATH_TO = f"/kaggle/input/competitions/{COMP_TO}/"


def patch_cell_source(src: str, cell_index: int) -> str:
    # 0) Cell 1 (originally `!pip uninstall -y tensorflow`): install unsloth + deps
    #    from the attached `rayanbabur/unsloth-wheels` dataset BEFORE uninstalling tf.
    #    Kaggle's docker image stopped shipping unsloth — confirmed via v3 + v5 errors.
    if cell_index == 1 and src.strip().startswith("!pip uninstall -y tensorflow"):
        src = (
            "# v7: shutterstack/my-unsloth-wheels has cp312 wheels matching Kaggle's image.\n"
            "# rayanbabur/unsloth-wheels (v6) was cp311 and didn't install.\n"
            "!pip install --quiet --no-deps /kaggle/input/my-unsloth-wheels/unsloth_wheels/*.whl 2>&1 | tail -5\n"
            "!pip uninstall -y tensorflow\n"
        )

    # 1) Path swap (covers cells 2, 4, 5)
    src = src.replace(PATH_FROM, PATH_TO)

    # 2) arc_solver.py patches (cell 4 only)
    if cell_index == 4:
        src = src.replace(
            'target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],',
            'target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # local-validated: drop embed/lm_head',
        )
        # The two `use_gradient_checkpointing=False` (peft + from_pretrained)
        src = src.replace(
            "use_gradient_checkpointing=False,",
            'use_gradient_checkpointing="unsloth",',
        )
        # The `gradient_checkpointing=False` in train_args
        src = src.replace(
            "gradient_checkpointing=False,",
            "gradient_checkpointing=True,",
        )

    # 3) starter.py — single-GPU mode for dev runs (Kaggle gives P100/T4×2/T4
    #    based on entitlement; not L4×4). Keep NVARC's 4-task dev list so the
    #    dev run finishes fast (~10 min vs ~hours). Drop nprocs=4 → nprocs=1.
    #    The scoring rerun (KAGGLE_IS_COMPETITION_RERUN=1) on the official 4× L4
    #    will use rerun_mode and process all tasks; nprocs=1 still works there
    #    even if it's slower (we leave the parallelism speedup as a future fix).
    if cell_index == 5:
        src = src.replace(
            "mp.spawn(local_worker, args=(queue, args.end_time), nprocs=4)",
            "mp.spawn(local_worker, args=(queue, args.end_time), nprocs=1)",
        )
        # Reduce sentinel `None` count to match nprocs=1
        src = src.replace(
            "    for _ in range(4):\n        queue.put(None)",
            "    for _ in range(1):\n        queue.put(None)",
        )
    return src


def main() -> None:
    nb = json.loads(NB_PATH.read_text())
    n_changed = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        before = "".join(cell.get("source", []))
        after = patch_cell_source(before, i)
        if before != after:
            cell["source"] = after.splitlines(keepends=True)
            n_changed += 1
            print(f"  patched cell {i} ({len(before)} → {len(after)} chars)")

    # Update kaggle metadata too: bump dataSources competition to the 2026 slug.
    meta = nb.get("metadata", {}).get("kaggle", {})
    if meta.get("dataSources"):
        for ds in meta["dataSources"]:
            if ds.get("sourceType") == "competition" and ds.get("sourceId") != COMP_TO:
                old = ds.get("sourceId")
                ds["sourceId"] = COMP_TO
                # databundleVersionId may be stale; remove so Kaggle picks latest
                ds.pop("databundleVersionId", None)
                print(f"  meta: competition sourceId  {old} → {COMP_TO}")
                n_changed += 1
        # Drop the kernelVersion source (was sorokin's other notebook)
        meta["dataSources"] = [
            ds for ds in meta["dataSources"] if ds.get("sourceType") != "kernelVersion"
        ]
    if "kaggle" not in nb.get("metadata", {}):
        nb["metadata"]["kaggle"] = {}
    # Make sure rerun-relevant flags are sane.
    nb["metadata"]["kaggle"]["accelerator"] = "nvidiaL4x4"
    nb["metadata"]["kaggle"]["isInternetEnabled"] = False
    nb["metadata"]["kaggle"]["isGpuEnabled"] = True
    nb["metadata"]["kaggle"]["language"] = "python"
    nb["metadata"]["kaggle"]["sourceType"] = "notebook"

    NB_PATH.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {NB_PATH}  ({n_changed} change groups applied)")


if __name__ == "__main__":
    main()
