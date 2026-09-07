from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_architects_llada_holdout",
    ROOT / "scripts" / "run_architects_llada_holdout.py",
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def test_generator_parser_has_no_solution_file_argument() -> None:
    destinations = {action.dest for action in runner.build_parser()._actions}
    assert "solutions" not in destinations
    assert "challenges" in destinations


def test_challenges_only_rejects_test_output_key() -> None:
    try:
        runner.challenges_only(
            {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]], "output": [[4]]}]},
            "task",
        )
    except ValueError as exc:
        assert "test output key present" in str(exc)
    else:
        raise AssertionError("expected test-output rejection")


def test_challenges_only_keeps_train_outputs_and_test_inputs() -> None:
    projected = runner.challenges_only(
        {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]},
        "task",
    )
    assert projected["train"][0]["output"] == [[2]]
    assert projected["test"][0] == {"input": [[3]]}


def test_prediction_extracts_predecoded_grids() -> None:
    grids = runner.grids_from_prediction(
        [{"predecoded_grids": [[[1, 2]], [[3, 4]]]}]
    )
    assert grids == [[[1, 2]], [[3, 4]]]
