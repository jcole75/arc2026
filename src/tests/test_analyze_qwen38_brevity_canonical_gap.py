import ast
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_qwen38_brevity_canonical_gap as analysis  # noqa: E402


def test_canonicalization_removes_comments_docstrings_and_preserves_code():
    source = '''"""module note"""
def transform(grid):
    """solver note"""
    # explanatory comment
    result = list(grid)
    return result
'''
    canonical, structural_sha = analysis.canonicalize_source(source)

    assert "module note" not in canonical
    assert "solver note" not in canonical
    assert "explanatory comment" not in canonical
    assert "def transform(grid):" in canonical
    assert "return result" in canonical
    assert len(structural_sha) == 64
    ast.parse(canonical)


def test_canonical_structural_hash_ignores_formatting_and_comments():
    left = "def transform(grid):\n    # comment\n    return grid\n"
    right = "def transform( grid ):\n return grid\n"

    left_source, left_sha = analysis.canonicalize_source(left)
    right_source, right_sha = analysis.canonicalize_source(right)

    assert left_source == right_source
    assert left_sha == right_sha


def test_saving_fraction_is_signed():
    assert analysis.saving_fraction(50, 100) == 0.5
    assert analysis.saving_fraction(100, 100) == 0.0
    assert analysis.saving_fraction(120, 100) == pytest.approx(-0.2)
