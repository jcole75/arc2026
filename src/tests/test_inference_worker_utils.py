import sys
from pathlib import Path

import pytest

try:
    from src.modules.inference_worker import _merge_refined_texts
except ModuleNotFoundError:  # pragma: no cover - fallback when running directly
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
from src.modules.inference_worker import RefineContext, _merge_refined_texts, _prepare_refine_inputs


@pytest.mark.parametrize(
    "baseline, refined, expected",
    [
        (["a", "b"], ["c", "d"], ["a", "b", "c", "d"]),
        (["a", "b"], ["b", "c"], ["a", "b", "c"]),
        ([], ["x"], ["x"]),
        (["orig"], [], ["orig"]),
    ],
)
def test_merge_refined_texts(baseline, refined, expected):
    assert _merge_refined_texts(baseline, refined) == expected


def test_prepare_refine_inputs_uses_baseline_when_enabled():
    context = RefineContext(enabled=True, replace_original=True, always_use_original=True)
    baseline = [["first", "second"], ["only"]]
    current = [["first", "second"], ["only"]]
    prepared = _prepare_refine_inputs(context, baseline, current)
    assert prepared == [["first", "first"], ["only"]]


def test_prepare_refine_inputs_passthrough_when_disabled():
    context = RefineContext(enabled=False)
    baseline = [["first", "second"]]
    current = [["pred1", "pred2"]]
    assert _prepare_refine_inputs(context, baseline, current) == current


def test_merge_refined_texts_without_dedupe_allows_duplicates():
    baseline = ["a"]
    refined = ["a", "b"]
    assert _merge_refined_texts(baseline, refined, dedupe=False) == ["a", "a", "b"]
