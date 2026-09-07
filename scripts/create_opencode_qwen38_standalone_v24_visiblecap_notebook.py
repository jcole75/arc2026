#!/usr/bin/env python3
"""Build v23 with a 25-minute visible-run clock and unchanged hidden budget."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import create_opencode_qwen38_standalone_v23_coverage_notebook as v23


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v24-visiblecap-kaggle.ipynb"


def source(cell: dict) -> str:
    value = cell.get("source") or []
    return "".join(value) if isinstance(value, list) else str(value)


def set_source(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)


def main() -> int:
    notebook = v23.build_notebook()
    replacements = 0
    old = "NUM_GPUS = 4\nTOTAL_RUN_SECONDS = 12 * 3600\nFINAL_BUFFER_SECONDS = 10 * 60\n"
    new = (
        "NUM_GPUS = 4\n"
        "_VISIBLE_SETTINGS_RERUN = str(os.getenv('KAGGLE_IS_COMPETITION_RERUN') or '').strip().lower() in {'1', 'true', 'yes', 'on', 'y'}\n"
        "VISIBLE_RUN_SECONDS = 25 * 60\n"
        "TOTAL_RUN_SECONDS = 12 * 3600 if _VISIBLE_SETTINGS_RERUN else VISIBLE_RUN_SECONDS\n"
        "FINAL_BUFFER_SECONDS = 10 * 60 if _VISIBLE_SETTINGS_RERUN else 2 * 60\n"
    )
    for cell in notebook.get("cells") or []:
        text = source(cell)
        if old in text:
            if text.count(old) != 1:
                raise RuntimeError("ambiguous settings clock fragment")
            set_source(cell, text.replace(old, new, 1))
            replacements += 1
    if replacements != 1:
        raise RuntimeError(f"expected one settings replacement, got {replacements}")
    metadata = notebook.setdefault("metadata", {})
    metadata["arc2026_v24_visible_cap"] = {
        "base": "v23-coverage",
        "visible_run_seconds": 1500,
        "visible_final_buffer_seconds": 120,
        "competition_rerun_seconds": 43200,
        "competition_rerun_final_buffer_seconds": 600,
        "purpose": "bound four-L4 public validation cost without changing the hidden rerun schedule",
    }
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n")
    joined = "".join(source(cell) for cell in notebook.get("cells") or [])
    print("Wrote", OUTPUT)
    print("Notebook SHA256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    print("Cell-source SHA256", hashlib.sha256(joined.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
