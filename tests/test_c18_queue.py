"""Reuse the C17 claim behavior probes against the actual C18 shell functions."""

from pathlib import Path

import pytest

import test_c17_queue as c17


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/memhole/gh200_queue/c18_low_dev40_job.sh"


@pytest.mark.parametrize("line,claimed", [
    ("- 2026-10-13 20:10 ARC-3: CLAIMS GPU", True),
    ("- 2026-10-13 20:10:00 CDT ARC-3: CLAIMS GPU", True),
    ("- 2026-10-13T20:10:00-05:00 ARC-3: CLAIMS GPU", True),
    ("ARC-3: CLAIMS GPU", True),
    ("- 2026-10-13 20:10 ARC-2: note 'ARC-3: CLAIMS GPU'", False),
])
def test_c18_actual_claim_predicate(tmp_path, monkeypatch, line, claimed):
    monkeypatch.setattr(c17, "SCRIPT", SCRIPT)
    c17.test_actual_shell_claim_predicate(tmp_path, line, claimed)


def test_c18_any_new_claim_line_is_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(c17, "SCRIPT", SCRIPT)
    c17.test_any_new_claim_line_is_detected_even_with_nonstandard_prefix(tmp_path)
