from pathlib import Path

import pytest

from scripts.salvage_opencode_scratch_solvers import completed_task_ids, fixture_for_task


def test_completed_task_ids_accepts_checkpoint_wrapper() -> None:
    payload = {"records": [{"task_id": "a"}, {"task_id": "a"}, {"task_id": "b"}]}
    assert completed_task_ids(payload) == {"a", "b"}


def test_fixture_for_task_requires_unique_exact_training_match(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "arc_data.json").write_text('{"train":[{"input":[[1]],"output":[[2]]}]}')
    task = {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}
    assert fixture_for_task(tmp_path, task) == fixture

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "arc_data.json").write_text((fixture / "arc_data.json").read_text())
    with pytest.raises(ValueError, match="found 2"):
        fixture_for_task(tmp_path, task)
