import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_opencode_submission_observations import build_curve, canonical, digest


def fixture_files(tmp_path):
    panel = {"a": {"test": [{"input": [[0]]}, {"input": [[0]]}]},
             "b": {"test": [{"input": [[0]]}]}}
    panel_path = tmp_path / "panel.json"
    panel_path.write_bytes(canonical(panel))
    solutions = tmp_path / "solutions.json"
    solutions.write_text(json.dumps({"a": [[[1]], [[2]]], "b": [[[3]]]}))
    submissions = [{"a": [{"attempt_1": [[9]], "attempt_2": [[1]]}]}, {}]
    events = []
    for i, payload in enumerate(submissions):
        name = f"submission-{i}.json"
        (tmp_path / name).write_bytes(canonical(payload))
        events.append({"submission_file": name, "submission_sha256": digest(canonical(payload)),
                       "observed_unix": 120+i*20, "startup_inclusive_observed_seconds": 20+i*20,
                       "checkpoint_unix": 118 if i == 0 else None, "query_labels_read": False})
    observations = tmp_path / "observations.jsonl"
    observations.write_text("".join(json.dumps(e)+"\n" for e in events))
    return panel_path, solutions, observations


def test_weighted_denominator_missing_queries_and_real_regression(tmp_path):
    panel, solutions, observations = fixture_files(tmp_path)
    result = build_curve(panel, solutions, observations, panel_sha256=digest(panel.read_bytes()), started_unix=100)
    assert result["task_count"] == 2 and result["query_count"] == 3
    first, second = result["points"]
    assert first["top1_points"] == 0
    assert first["top2_points"] == .5 and first["top2_percent"] == 25
    assert first["startup_inclusive_seconds"] == 18
    assert second["startup_inclusive_seconds"] == 40
    assert second["top2_points"] == 0  # No oracle cumulative maximum.
    assert not result["run_completion_claimed"]


@pytest.mark.parametrize("mutation", ["hash", "clock", "label"])
def test_reject_mismatched_evidence(tmp_path, mutation):
    panel, solutions, observations = fixture_files(tmp_path)
    events = [json.loads(line) for line in observations.read_text().splitlines()]
    if mutation == "hash":
        (tmp_path / events[0]["submission_file"]).write_text("{}")
    elif mutation == "clock":
        events[0]["checkpoint_unix"] = 121
    else:
        events[0]["query_labels_read"] = True
    observations.write_text("".join(json.dumps(e)+"\n" for e in events))
    with pytest.raises(ValueError):
        build_curve(panel, solutions, observations, panel_sha256=digest(panel.read_bytes()), started_unix=100)
