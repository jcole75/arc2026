"""Host-only C17 scoring fixtures, including placeholders, union and token costs."""

import copy
import json

import pytest
from scripts import score_answer_repair as grader


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_records(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(tmp_path):
    low, reference = tmp_path / "low", tmp_path / "reference"
    low.mkdir()
    reference.mkdir()
    challenges, solutions = tmp_path / "challenges.json", tmp_path / "solutions.json"
    write_json(
        challenges,
        {"fixture": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[i]]} for i in range(3)]}},
    )
    write_json(solutions, {"fixture": [[[i]] for i in range(3)]})
    rows = [
        {
            "task": "fixture",
            "test_index": i,
            "attempt": 1,
            "finish": "stop",
            "parsed": i == 0,
            "usage": {"prompt_tokens": 5, "completion_tokens": 100, "total_tokens": 105},
        }
        for i in range(3)
    ]
    sub = {"fixture": [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in rows]}
    write_records(low / "records.jsonl", rows)
    write_json(low / "submission.json", sub)
    e_rows = [{**r, "parsed": r["test_index"] == 1} for r in rows]
    e_sub = copy.deepcopy(sub)
    e_sub["fixture"][1]["attempt_1"] = [[1]]
    write_records(reference / "records.jsonl", e_rows)
    write_json(reference / "submission.json", e_sub)
    repaired = copy.deepcopy(rows)
    repaired_sub = copy.deepcopy(sub)
    for i, count in ((1, 20), (2, 30)):
        repaired[i].update(
            repair_parsed=True,
            repair_grid=[[i]],
            repair_finish="stop",
            repair_usage={"prompt_tokens": 105, "completion_tokens": count, "total_tokens": 105 + count},
        )
        repaired_sub["fixture"][i]["attempt_1"] = [[i]]
    write_records(low / "records_repaired.jsonl", repaired)
    write_json(low / "submission_repaired.json", repaired_sub)
    write_json(
        low / "repair_summary.json",
        {
            "complete": True,
            "requests_launched": 2,
            "responses_received": 2,
            "errors": 0,
            "unreturned_requests": 0,
            "recovered_answers": 2,
            "repair_tokens": {"completion_tokens": 50},
        },
    )
    write_json(low / "repair_manifest.json", {"fixture": True})
    return low, reference, challenges, solutions


def score(paths, **kwargs):
    return grader.score(*paths, expected_outputs=3, expected_reference_correct=1, **kwargs)


def test_recovered_exact_and_union_count_once_and_include_all_tokens(tmp_path):
    result = score(fixture(tmp_path))
    assert result["low_original"]["correct_outputs"] == 1
    assert result["reference_arm_e"]["correct_outputs"] == 1
    assert result["original_union_with_arm_e"] == 2
    assert result["repair"]["recovered_correct"] == 2
    assert result["repair"]["completion_tokens_per_recovered_solve"] == 25
    assert result["low_repaired"]["correct_outputs"] == 3
    assert result["low_repaired"]["completion_tokens"] == 350
    assert result["low_repaired"]["completion_tokens_per_solve"] == pytest.approx(350 / 3)
    assert result["union_with_arm_e"]["correct_outputs"] == 3
    assert result["union_with_arm_e"]["completion_tokens"] == 650
    assert result["union_with_arm_e"]["repair_new_vs_original_union"] == 1
    assert result["union_with_arm_e"]["low_unique_vs_arm_e"] == 2


def test_baseline_only_does_not_require_repair_outputs(tmp_path):
    paths = fixture(tmp_path)
    for name in ("records_repaired.jsonl", "submission_repaired.json", "repair_summary.json", "repair_manifest.json"):
        (paths[0] / name).unlink()
    result = score(paths, baseline_only=True)
    # Reference's unparsed [[0]] equals output 0's true answer; it must not count.
    assert result["reference_arm_e"]["correct_outputs"] == 1
    assert "repair" not in result


def test_changed_original_usage_is_rejected(tmp_path):
    paths = fixture(tmp_path)
    rows = list(grader.records(paths[0] / "records_repaired.jsonl").values())
    rows[0]["usage"]["completion_tokens"] = 0
    write_records(paths[0] / "records_repaired.jsonl", rows)
    with pytest.raises(ValueError, match="original record fields"):
        score(paths)


def test_modified_original_answer_is_rejected(tmp_path):
    paths = fixture(tmp_path)
    sub = grader.read_json(paths[0] / "submission_repaired.json")
    sub["fixture"][0]["attempt_1"] = [[8]]
    write_json(paths[0] / "submission_repaired.json", sub)
    with pytest.raises(ValueError, match="recorded candidate"):
        score(paths)


def test_over_cap_reference_answer_is_reported_only_in_raw_score(tmp_path):
    paths = fixture(tmp_path)
    rows = list(grader.records(paths[1] / "records.jsonl").values())
    rows[1]["usage"]["completion_tokens"] = 110000
    write_records(paths[1] / "records.jsonl", rows)
    result = score(paths)
    assert result["reference_arm_e"]["correct_outputs"] == 1
    assert result["reference_arm_e_production_cap"]["correct_outputs"] == 0
    assert result["reference_arm_e_production_cap"]["completion_tokens"] == 102600
