from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_nvarc_opencode_ensemble_notebook as ensemble_builder  # noqa: E402
import create_opencode_qwen38_fp8_tp2x2_easy4_bounded8k_code32k_notebook as builder  # noqa: E402


def test_bounded8k_code32k_easy4_contract() -> None:
    notebook = builder.build_notebook()
    settings = ensemble_builder._text(notebook["cells"][1]["source"])
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 16384" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False" in settings
    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 4" in settings
    assert "TOTAL_RUN_SECONDS = 100 * 60" in settings
    intro = ensemble_builder._text(notebook["cells"][0]["source"])
    assert "matched GH200 easy4 control" in intro
