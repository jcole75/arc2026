from pathlib import Path
import inspect
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from train_qwen35_arc_text_lora import Example, _build_parser, _cached_evaluation, main


def _example(task_id="a", test_index=0, view=0):
    return Example(task_id, test_index, view, "p", [[1]], [1], [1])


def test_cached_evaluation_requires_exact_ordered_query_keys():
    result = {
        "rows_detail": [
            {"task_id": "a", "test_index": 0, "view": 0},
            {"task_id": "b", "test_index": 1, "view": 0},
        ]
    }
    examples = [_example("a", 0), _example("b", 1)]
    assert _cached_evaluation({"base_dev": result}, "base_dev", examples) is result
    with pytest.raises(ValueError, match="keys do not match"):
        _cached_evaluation({"base_dev": result}, "base_dev", list(reversed(examples)))


def test_cached_evaluation_rejects_missing_rows():
    with pytest.raises(ValueError, match="rows_detail"):
        _cached_evaluation({"base_dev": {}}, "base_dev", [_example()])


def test_max_train_updates_defaults_to_full_epoch():
    args = _build_parser().parse_args(["--model-path", "model"])
    assert args.max_train_updates is None


def test_max_train_updates_accepts_explicit_budget():
    args = _build_parser().parse_args(
        ["--model-path", "model", "--max-train-updates", "64"]
    )
    assert args.max_train_updates == 64


def test_training_checkpoint_is_saved_before_post_training_evaluation():
    source = inspect.getsource(main)
    checkpoint_position = source.index('output_dir / "training_checkpoint.json"')
    dev_evaluation_position = source.index('label="sft-dev"')
    assert checkpoint_position < dev_evaluation_position
