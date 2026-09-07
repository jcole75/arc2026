from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_opencode_failed_program_seeds import is_stub


def test_stub_detection_preserves_actual_failed_implementations():
    assert is_stub('def transform(grid): raise NotImplementedError("TODO")')
    assert is_stub('def transform(grid):\n    "doc"\n    raise NotImplementedError')
    assert not is_stub('def transform(grid): return [[0]]')
    assert not is_stub('def transform(grid):\n    result = grid[:]\n    raise NotImplementedError()')
