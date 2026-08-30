from __future__ import annotations

import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_qwen38_fp8_c8_bounded8_from_submitted_c6 as builder


def _text(value: object) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def test_submitted_c6_source_has_pinned_semantic_hash() -> None:
    submitted = json.loads(builder.SUBMITTED_C6_NOTEBOOK.read_text(encoding="utf-8"))
    assert builder.semantic_sha256(submitted) == builder.SUBMITTED_C6_SEMANTIC_SHA256


def test_c8_bounded8_changes_only_the_frozen_scheduler_and_panel() -> None:
    submitted = json.loads(builder.SUBMITTED_C6_NOTEBOOK.read_text(encoding="utf-8"))
    challenger = builder.build_challenger(submitted)
    assert len(challenger["cells"]) == len(submitted["cells"]) == 5
    assert _text(challenger["cells"][2]["source"]) == _text(submitted["cells"][2]["source"])
    assert _text(challenger["cells"][3]["source"]) == _text(submitted["cells"][3]["source"])

    settings = _text(challenger["cells"][1]["source"])
    panel = re.search(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        settings,
        re.DOTALL,
    )
    assert panel is not None
    assert panel.group(0).count('"') == 16
    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 8" in settings
    runtime = _text(challenger["cells"][4]["source"])
    assert '"--max-num-seqs", "4"' in runtime

    reverted = json.loads(json.dumps(challenger))
    intro = _text(reverted["cells"][0]["source"]).replace(
        "up to four admitted sequences; eight task workers fill the eight measured KV-cache slots",
        "up to three admitted sequences; six task workers fill the six measured KV-cache slots",
    )
    reverted["cells"][0]["source"] = intro
    submitted_settings = _text(submitted["cells"][1]["source"])
    submitted_panel = re.search(
        r"EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR",
        submitted_settings,
        re.DOTALL,
    )
    assert submitted_panel is not None
    reverted_settings = settings.replace(panel.group(0), submitted_panel.group(0)).replace(
        "ENSEMBLE_OPENCODE_CONCURRENCY = 8",
        "ENSEMBLE_OPENCODE_CONCURRENCY = 6",
    )
    reverted["cells"][1]["source"] = reverted_settings
    reverted["cells"][4]["source"] = _text(reverted["cells"][4]["source"]).replace(
        '"--max-num-seqs", "4"',
        '"--max-num-seqs", "3"',
    )
    assert builder.semantic_sha256(reverted) == builder.SUBMITTED_C6_SEMANTIC_SHA256


def test_checked_in_bounded8_matches_submitted_source_builder() -> None:
    submitted = json.loads(builder.SUBMITTED_C6_NOTEBOOK.read_text(encoding="utf-8"))
    checked_in = json.loads(builder.OUTPUT_NOTEBOOK.read_text(encoding="utf-8"))
    assert checked_in == builder.build_challenger(submitted)
