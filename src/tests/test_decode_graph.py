#!/usr/bin/env python3
"""
Unit tests for the ARC decode graph state machine.
"""

from __future__ import annotations

import pytest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.decode_graph import build_arc_decode_graph


@pytest.mark.parametrize(
    "text",
    [
        "5 2 2 01 01 10",
        "5 2 2 01 01 10.",
    ],
)
def test_validate_standard_sequence(text: str):
    graph = build_arc_decode_graph()
    assert graph.validate(text)


def test_validate_reject_totals_mismatch():
    graph = build_arc_decode_graph()
    assert not graph.validate("6 2 2 01 01 10")


def test_validate_reject_bad_symbol():
    graph = build_arc_decode_graph()
    assert not graph.validate("5 2 2 01 02 10")


def test_validate_requires_full_rows():
    graph = build_arc_decode_graph()
    assert graph.validate("7 2 3 012 012 210")
    assert not graph.validate("7 2 3 012 01 210")


def test_validate_without_trailing_period():
    graph = build_arc_decode_graph(allow_trailing_period=False)
    assert graph.validate("5 3 1 0 0 0 0")
    assert not graph.validate("5 3 1 0 0 0 0.")
