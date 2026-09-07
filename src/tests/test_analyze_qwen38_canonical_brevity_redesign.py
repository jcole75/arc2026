from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_qwen38_canonical_brevity_redesign as redesign  # noqa: E402


def test_schema_is_versioned():
    assert redesign.SCHEMA_VERSION == "qwen38-canonical-brevity-redesign-v1"


def test_imported_canonicalization_collapses_surface_variants():
    left, left_sha = redesign.canonicalize_source(
        'def transform(grid):\n    """note"""\n    return grid\n'
    )
    right, right_sha = redesign.canonicalize_source(
        "def transform( grid ):\n # note\n return grid\n"
    )

    assert left == right
    assert left_sha == right_sha
