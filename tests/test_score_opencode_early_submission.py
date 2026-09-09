import json
from pathlib import Path

import pytest
from scripts import opencode_early_submission as publisher
from scripts.score_opencode_early_submission import score_checkpoint

from tests import test_opencode_early_submission as base


setup = base.setup
add_candidate = base.add_candidate


def test_partial_multiquery_score_uses_task_macro_full_denominator(setup, tmp_path):
    options, _ = setup
    add_candidate(options, fail_second=True)
    receipt = publisher.publish_submission(**options)
    directory = Path(receipt["submission_path"]).parent
    solutions = tmp_path / "host-solutions.json"
    solutions.write_text(json.dumps({"abcdef12": [[[5]], [[9]]], "abcdef13": [[[2]]]}))
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    result = score_checkpoint(checkpoint_dir=directory, solutions_path=solutions,
                              output_root=tmp_path / "scores")
    assert result["top2_points"] == .5
    assert result["official_equivalent_top2"] == .25
    assert result["expected_tasks"] == 2
    assert result["expected_queries"] == 3
    assert result["available_queries"] == 1
    assert result["score_status"] == "interim_prediction_checkpoint"
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    assert score_checkpoint(checkpoint_dir=directory, solutions_path=solutions,
                            output_root=tmp_path / "scores") == result


def test_second_answer_and_missing_gold(setup, tmp_path):
    options, _ = setup
    add_candidate(options)
    add_candidate(options, offset=2, exact=0, ordinal=1)
    receipt = publisher.publish_submission(**options)
    directory = Path(receipt["submission_path"]).parent
    solutions = tmp_path / "solutions.json"
    solutions.write_text(json.dumps({"abcdef12": [[[6]], [[0]]], "abcdef13": [[[2]]]}))
    result = score_checkpoint(checkpoint_dir=directory, solutions_path=solutions,
                              output_root=tmp_path / "scores")
    assert result["official_equivalent_top1"] == 0
    assert result["official_equivalent_top2"] == .5
    solutions.write_text('{}')
    with pytest.raises(ValueError, match="mapping"):
        score_checkpoint(checkpoint_dir=directory, solutions_path=solutions,
                         output_root=tmp_path / "scores")
