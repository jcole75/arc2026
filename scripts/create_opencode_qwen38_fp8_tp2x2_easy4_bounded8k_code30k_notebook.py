#!/usr/bin/env python3
"""Build the TP2x2 easy4 gate with bounded 8K planning and 30K coding."""

from __future__ import annotations

import json
from pathlib import Path

import create_nvarc_opencode_ensemble_notebook as ensemble_builder
import create_opencode_qwen38_fp8_tp2x2_easy4_notebook as base_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / (
    "notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c4-"
    "easy4-bounded8k-code30k-kaggle.ipynb"
)


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one settings fragment, found {count}: {old}")
    return source.replace(old, new, 1)


def build_notebook() -> dict:
    notebook = base_builder.build_notebook()
    settings = ensemble_builder._text(notebook["cells"][1]["source"])
    for old, new in (
        ("ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 28672", "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 30000"),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 28672",
            "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 16384",
        ),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True",
            "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False",
        ),
    ):
        settings = _replace_once(settings, old, new)
    notebook["cells"][1]["source"] = ensemble_builder._lines(settings)

    intro = ensemble_builder._text(notebook["cells"][0]["source"])
    intro += (
        "\nThis corrective gate bounds planning at 8K tokens with a 16K "
        "precommit response ceiling, then allows a 30K coding response. The "
        "30K cap retains nearly all of the successful 32K GH200 envelope while "
        "leaving roughly 2K tokens of tool-turn headroom inside the 65,536-token "
        "Kaggle model context.\n"
    )
    notebook["cells"][0]["source"] = ensemble_builder._lines(intro)
    return notebook


def main() -> int:
    for path in ensemble_builder.EMBEDDED_FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    OUTPUT.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
