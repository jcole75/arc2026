#!/usr/bin/env python3
"""Build the matched TP2x2 easy4 gate with a throughput-safe 16K cap."""

from __future__ import annotations

import json
from pathlib import Path

import create_nvarc_opencode_ensemble_notebook as ensemble_builder
import create_opencode_qwen38_fp8_tp2x2_easy4_notebook as base_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/arc2026-opencode-qwen38-fp8-tp2x2-65k-c4-easy4-16k-kaggle.ipynb"


def build_notebook() -> dict:
    notebook = base_builder.build_notebook()
    settings = ensemble_builder._text(notebook["cells"][1]["source"])
    for old, new in (
        ("ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 28672", "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 16384"),
        ("ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 28672", "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 16384"),
    ):
        if settings.count(old) != 1:
            raise RuntimeError(f"expected one settings fragment: {old}")
        settings = settings.replace(old, new, 1)
    notebook["cells"][1]["source"] = ensemble_builder._lines(settings)
    intro = ensemble_builder._text(notebook["cells"][0]["source"])
    intro += (
        "\nThis retry caps each agent generation and precommit generation at 16K. "
        "The matched 28K gate cleanly served four requests but none reached an "
        "atomic task boundary in 90 minutes; two initial generations alone consumed "
        "the full 28,672-token cap. The lower cap tests usable solves per hour.\n"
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
