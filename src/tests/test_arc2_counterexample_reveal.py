from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest


def load_module() -> ModuleType:
    path = Path(__file__).parents[1] / "modules" / "arc2_counterexample_reveal.py"
    spec = importlib.util.spec_from_file_location("arc2_counterexample_reveal", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = load_module()
initial_reveal = MODULE.initial_reveal
model_visible_task = MODULE.model_visible_task
model_visible_probe = MODULE.model_visible_probe
next_probe_index = MODULE.next_probe_index
next_reveal = MODULE.next_reveal
stable_pair_order = MODULE.stable_pair_order


TASK = {
    "train": [
        {"input": [[1, 1], [1, 1]], "output": [[2, 2], [2, 2]]},
        {"input": [[3]], "output": [[4]]},
        {"input": [[5, 5]], "output": [[6, 6]]},
    ],
    "test": [{"input": [[7]]}],
}


def test_smallest_pair_is_revealed_first_and_test_labels_are_absent() -> None:
    assert stable_pair_order(TASK) == (1, 2, 0)
    revealed = initial_reveal(TASK)
    visible = model_visible_task(TASK, revealed)
    assert visible["train"] == [TASK["train"][1]]
    assert visible["test"] == [{"input": [[7]]}]
    assert "output" not in visible["test"][0]


def test_two_pair_initial_reveal_uses_frozen_size_order() -> None:
    revealed = initial_reveal(TASK, count=2)
    assert revealed == (1, 2)
    visible = model_visible_probe(TASK, revealed)
    assert visible["train"] == [TASK["train"][1], TASK["train"][2]]
    assert visible["probe"] == {"training_index": 0, "input": [[1, 1], [1, 1]]}


@pytest.mark.parametrize("count", [0, -1, 4, True])
def test_initial_reveal_rejects_invalid_count(count: object) -> None:
    with pytest.raises(ValueError, match="initial reveal count"):
        initial_reveal(TASK, count=count)  # type: ignore[arg-type]


def test_host_accepts_before_all_pairs_are_revealed() -> None:
    decision = next_reveal(TASK, (1,), [True, True, True], reveal_cap=3)
    assert decision.status == "accept"
    assert decision.revealed_indices == (1,)
    assert decision.newly_revealed_index is None


def test_successive_probe_shows_next_input_but_not_its_output() -> None:
    assert next_probe_index(TASK, (1,)) == 2
    visible = model_visible_probe(TASK, (1,))
    assert visible["probe"] == {"training_index": 2, "input": [[5, 5]]}
    assert "output" not in visible["probe"]
    assert visible["train"] == [TASK["train"][1]]
    assert "output" not in visible["test"][0]


def test_successive_probe_is_absent_after_all_pairs_are_revealed() -> None:
    assert next_probe_index(TASK, (1, 2, 0)) is None
    assert model_visible_probe(TASK, (1, 2, 0))["probe"] is None


def test_first_hidden_failure_in_frozen_order_is_revealed() -> None:
    decision = next_reveal(TASK, (1,), [False, True, False], reveal_cap=3)
    assert decision.status == "reveal_counterexample"
    assert decision.newly_revealed_index == 2
    assert decision.revealed_indices == (1, 2)
    assert decision.failing_indices == (2, 0)


def test_failure_on_visible_pair_requests_repair_without_reveal() -> None:
    decision = next_reveal(TASK, (1,), [True, False, True], reveal_cap=3)
    assert decision.status == "repair_revealed"
    assert decision.revealed_indices == (1,)


def test_cap_escalates_without_leaking_another_pair() -> None:
    decision = next_reveal(TASK, (1, 2), [False, True, True], reveal_cap=2)
    assert decision.status == "escalate"
    assert decision.revealed_indices == (1, 2)
    assert decision.newly_revealed_index is None


def test_model_projection_rejects_test_output() -> None:
    labeled = copy.deepcopy(TASK)
    labeled["test"][0]["output"] = [[8]]
    with pytest.raises(ValueError, match="label"):
        model_visible_task(labeled, (1,))
