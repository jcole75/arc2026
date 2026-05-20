import random
from pathlib import Path
import sys

try:
    from src.modules.grid_utils import grid_to_string, output_prefix
    from src.modules.pipeline_orchestrator import (
        _build_self_ttt_target_training_items,
        _normalize_self_ttt_label_source,
        _resolve_self_ttt_target_total,
        _select_self_ttt_label_from_candidates,
        _select_self_ttt_seed_items,
    )
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.grid_utils import grid_to_string, output_prefix  # type: ignore
    from src.modules.pipeline_orchestrator import (  # type: ignore
        _build_self_ttt_target_training_items,
        _normalize_self_ttt_label_source,
        _resolve_self_ttt_target_total,
        _select_self_ttt_label_from_candidates,
        _select_self_ttt_seed_items,
    )


def _legacy_target(grid: list[list[int]]) -> str:
    return f" {output_prefix(grid)}{grid_to_string(grid)}."


def test_resolve_self_ttt_target_total_respects_global_and_per_task_caps():
    cfg = {"target_total_items": 10, "items_per_task": 2}

    assert _resolve_self_ttt_target_total(cfg, 3) == 6
    assert _resolve_self_ttt_target_total({"items_per_task": 2}, 3) == 6
    assert _resolve_self_ttt_target_total({"target_total_items": 10}, 3) == 10


def test_select_self_ttt_seed_items_balances_across_tasks():
    base_item = {
        "prompt": "prompt",
        "target": _legacy_target([[0, 1], [1, 0]]),
        "prompt_task": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]},
    }
    items = [
        dict(base_item, task_key="task_a", prompt="a0"),
        dict(base_item, task_key="task_a", prompt="a1"),
        dict(base_item, task_key="task_b", prompt="b0"),
        dict(base_item, task_key="task_b", prompt="b1"),
    ]

    selected = _select_self_ttt_seed_items(
        items,
        target_total=4,
        items_per_task=1,
        rng=random.Random(0),
    )

    assert len(selected) == 2
    assert {item["task_key"] for item in selected} == {"task_a", "task_b"}


def test_select_self_ttt_label_filters_incorrect_answers_unless_allowed():
    correct = _legacy_target([[0, 1], [1, 0]])
    wrong = _legacy_target([[1, 1], [1, 1]])

    chosen, is_correct = _select_self_ttt_label_from_candidates(
        [wrong, correct],
        correct,
        allow_incorrect_answers=False,
    )
    assert chosen == correct
    assert is_correct is True

    chosen, is_correct = _select_self_ttt_label_from_candidates(
        [wrong],
        correct,
        allow_incorrect_answers=False,
    )
    assert chosen is None
    assert is_correct is False

    chosen, is_correct = _select_self_ttt_label_from_candidates(
        [wrong],
        correct,
        allow_incorrect_answers=True,
    )
    assert chosen == wrong
    assert is_correct is False


def test_normalize_self_ttt_label_source_defaults_to_generated():
    assert _normalize_self_ttt_label_source(None) == "generated"
    assert _normalize_self_ttt_label_source("generated") == "generated"
    assert _normalize_self_ttt_label_source("target") == "target"
    assert _normalize_self_ttt_label_source("ground_truth") == "target"


def test_build_self_ttt_target_training_items_uses_known_labels():
    target = _legacy_target([[0, 1], [1, 0]])
    items = [
        {
            "prompt": "prompt",
            "target": target,
            "task_key": "task_a",
            "augmentation": {"name": "aug"},
            "prompt_task": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]},
        }
    ]

    train_items, stats = _build_self_ttt_target_training_items(items)

    assert stats["label_source"] == "target"
    assert stats["requested_items"] == 1
    assert stats["kept_items"] == 1
    assert stats["correct_items"] == 1
    assert stats["incorrect_items"] == 0
    assert train_items == [
        {
            "prompt": "prompt",
            "target": target,
            "correct_answer": target,
            "task_key": "task_a",
            "augmentation": {"name": "aug"},
            "self_ttt_label_correct": True,
            "self_ttt_label_source": "target",
        }
    ]
