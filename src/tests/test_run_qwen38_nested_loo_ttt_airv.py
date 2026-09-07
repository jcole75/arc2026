from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_qwen38_nested_loo_ttt_airv",
    ROOT / "scripts" / "run_qwen38_nested_loo_ttt_airv.py",
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def test_generator_parser_has_no_solution_file_argument() -> None:
    destinations = {action.dest for action in runner._parser()._actions}

    assert "solutions" not in destinations
    assert "challenges" in destinations


def test_pixel_accuracy_rejects_wrong_shape() -> None:
    assert runner._pixel_accuracy([[1, 2]], [[1], [2]]) == 0.0
    assert runner._pixel_accuracy([[1, 2], [3, 0]], [[1, 2], [3, 4]]) == 0.75


def test_validation_rows_pair_only_with_outer_targets() -> None:
    folds = runner.build_nested_loo_folds(
        {
            "task": {
                "train": [
                    {"input": [[1]], "output": [[2]]},
                    {"input": [[3]], "output": [[4]]},
                ],
                "test": [{"input": [[5]]}],
            }
        },
        ["task"],
        views=("identity",),
    )

    rows = runner._validation_ttt_rows(folds[0])

    assert rows[0].target == [[2]]
    assert folds[0].heldout_train_index not in folds[0].adaptation_train_indices


def test_budget_summary_requires_three_of_four_view_exactness() -> None:
    observations = [
        {
            "fold_exact_3_of_4": True,
            "pixel_accuracy": 0.8,
            "mean_target_nll": 0.4,
        },
        {
            "fold_exact_3_of_4": False,
            "pixel_accuracy": 0.6,
            "mean_target_nll": 0.8,
        },
    ]

    metric = runner._summarize_budget("task", 1, observations)

    assert metric.exact_folds == 1
    assert metric.exact_tasks == 0
    assert metric.pixel_accuracy == 0.7
    assert metric.mean_target_nll == pytest.approx(0.6)


def test_unload_adapter_supports_peft_lora_base_model_api(monkeypatch) -> None:
    expected = object()

    class LoraBase:
        def unload(self):
            return expected

    class Wrapper:
        base_model = LoraBase()

    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.gc, "collect", lambda: 0)

    assert runner._unload_adapter(Wrapper()) is expected
