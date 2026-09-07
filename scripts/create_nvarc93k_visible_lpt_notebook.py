#!/usr/bin/env python3
"""Create the label-safe four-L4 LPT candidate from the frozen NVARC93k notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
OUTPUT = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-visible-lpt-kaggle.ipynb"
EXPECTED_SOURCE_SHA256 = "b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19"
EVIDENCE = ROOT / "eval_out/nvarc93k_runtime_ordering_stats_20260901/result.json"
EXPECTED_EVIDENCE_SHA256 = "2c2b0c9d1c60e490860763a6e7f9254f4e8cb3e027a64bda0480c6174d80406a"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
        raise SystemExit("frozen source notebook hash drift")
    if sha256(EVIDENCE) != EXPECTED_EVIDENCE_SHA256:
        raise SystemExit("runtime-ordering evidence hash drift")
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][6]["source"])
    old = (
        "    # Label-safe shortest-job-first: use only training pairs and test inputs.\n"
        "    keys = sorted(data.keys(), key=lambda key: (visible_task_cells(data[key]), key))\n"
    )
    new = (
        "    # Label-safe longest-processing-time scheduling across four dynamic workers.\n"
        "    # Frozen evidence: visible size vs runtime rho=0.9029; 30-task c4 tail\n"
        "    # fell from 1807.2s natural / 1927.5s SPT to 1664.4s visible-size LPT.\n"
        "    # Only training grids and test inputs contribute to this ordering key.\n"
        "    keys = sorted(\n"
        "        data.keys(),\n"
        "        key=lambda key: (-visible_task_cells(data[key]), key),\n"
        "    )\n"
    )
    if source.count(old) != 1:
        raise SystemExit("visible SJF source block drift")
    source = source.replace(old, new, 1)
    notebook["cells"][6]["source"] = source.splitlines(keepends=True)
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} sha256={sha256(OUTPUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
