from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_codet5_large_holdout_ttt",
    ROOT / "scripts" / "run_codet5_large_holdout_ttt.py",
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


def test_ttt_rows_use_only_train_pair_labels() -> None:
    rows = runner.ttt_rows_from_aug(
        {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
            ],
            "test": [{"input": [[9]]}],
        }
    )
    assert len(rows) == 2
    assert all("prompt" in row and "target" in row for row in rows)


def test_vote_prefers_majority_then_runner_up() -> None:
    first, second = runner.vote_grids([[[1]], [[2]], [[1]]])
    assert first == [[1]]
    assert second == [[2]]
