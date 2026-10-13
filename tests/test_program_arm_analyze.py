"""Synthetic host scoring, with cap matching and cumulative snapshot accounting."""

import copy
import json

import pytest
from scripts import program_arm_analyze as analyze


TASKS = {
    "one": {"train": [], "test": [{"input": [[1]]}]},
    "two": {"train": [], "test": [{"input": [[2]]}]},
    "missing": {"train": [], "test": [{"input": [[0]]}]},
}
SOLUTIONS = {"one": [[[1]]], "two": [[[2]]], "missing": [[[0]]]}


def write_run(path, records, submission=None, manifest=None):
    path.mkdir()
    (path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (path / "submission.json").write_text(json.dumps(submission or {}))
    if manifest:
        (path / "run_manifest.json").write_text(json.dumps(manifest))
    return path


def base_run(tmp_path):
    records = [
        {
            "task": t,
            "test_index": 0,
            "attempt": 1,
            "parsed": True,
            "finish": "stop",
            "usage": {"completion_tokens": tokens},
        }
        for t, tokens in (("one", 12), ("two", 21), ("missing", 5))
    ]
    sub = {t: [{"attempt_1": SOLUTIONS[t][0]}] for t in SOLUTIONS}
    return write_run(tmp_path / "base", records, sub)


def round_receipt(number, grid, passed, tokens, hidden=None, phase=None):
    receipt = {
        "round": number,
        "max_tokens": 20,
        "finish": "stop",
        "program_sha256": f"hash{number}",
        "usage": {"completion_tokens": tokens, "prompt_tokens": 5},
        "model_grid": grid,
        "verification": {
            "all_train_pass": passed,
            "visible_train_pass": passed,
            "test": [{"test_index": 0, "produced": grid}],
            "heldout": hidden,
        },
    }
    if phase:
        receipt["phase"] = phase
    return receipt


def test_deduplicates_snapshots_and_reproduces_cap_semantics(tmp_path):
    first = {
        "task": "one",
        "test_index": 0,
        "attempt": 1,
        "candidate_a": None,
        "candidate_b": [[9]],
        "verified": False,
        "rounds": [round_receipt(1, [[9]], False, 10)],
        "complete": False,
    }
    final = {
        **first,
        "candidate_a": [[1]],
        "candidate_b": [[3]],
        "verified": True,
        "complete": True,
        "candidate_a_source": {"test_index": 0, "round": 2},
        "rounds": [*first["rounds"], round_receipt(2, [[1]], True, 20)],
    }
    other = {
        "task": "two",
        "test_index": 0,
        "candidate_a": [[2]],
        "candidate_b": [[2]],
        "verified": True,
        "complete": True,
        "rounds": [round_receipt(1, [[2]], True, 15)],
    }
    run = write_run(tmp_path / "run", [first, final, other])
    result = analyze.analyze(run, TASKS, SOLUTIONS, base_run(tmp_path), base_cap=20)
    shared = result["observed_matched"]
    assert result["coverage"]["snapshots"] == 3 and result["coverage"]["observed_outputs"] == 2
    assert result["tokens_and_rounds"]["returned_completion_tokens"] == 45
    assert shared["base"]["correct"] == 1 and shared["base"]["raw_correct"] == 2
    assert shared["base"]["capped_completion_tokens"] == 32 and shared["base"]["raw_completion_tokens"] == 33
    assert shared["candidates"]["A"]["correct"] == 2 and shared["candidates"]["A"]["new"] == 1
    assert shared["candidates"]["B"]["lost"] == 1
    assert result["full_selected_panel_missing_unsolved"]["candidates"]["attempt_1"]["correct"] == 2
    assert result["full_selected_panel_missing_unsolved"]["base"]["correct"] == 2
    precision = result["precision"]["test_precision"]
    assert precision["verified_output"]["precision"] == 1
    assert precision["verified_initial"]["outputs"] == precision["verified_repaired"]["outputs"] == 1
    assert result["tokens_and_rounds"]["added_correct_beyond_initial_candidates"] == 1


def test_heldout_precision_excludes_repaired_revealed_checks(tmp_path):
    hidden = {"checked": True, "blind": True, "pass": False}
    initial = round_receipt(1, [[9]], False, 10, hidden)
    initial["verification"]["visible_train_pass"] = True
    final = round_receipt(2, [[1]], True, 20, {"checked": True, "blind": False, "pass": True})
    rec = {
        "task": "one",
        "test_index": 0,
        "mode": "heldout_pair",
        "heldout_index": 2,
        "complete": True,
        "verified": True,
        "candidate_a": [[1]],
        "candidate_b": [[1]],
        "rounds": [initial, final],
        "candidate_a_source": {"round": 2, "test_index": 0},
    }
    run = write_run(tmp_path / "run", [rec], manifest={"targets": [["one", 0]]})
    result = analyze.analyze(run, TASKS, SOLUTIONS, base_run(tmp_path), base_cap=20)
    p = result["precision"]
    assert p["blind_heldout_pass_rate"] == {"passed": 0, "checked": 1, "rate": 0}
    assert p["test_precision"]["blind_heldout_fail"]["precision"] == 0
    assert "blind_heldout_pass" not in p["test_precision"]
    assert p["test_precision"]["verified_repaired"]["precision"] == 1
    assert result["agreement"]["A_B"]["agree_precision"] == 1


def test_v2_policy_primary_d_and_distinct_a_over_c(tmp_path):
    rec = {
        "task": "one",
        "test_index": 0,
        "mode": "direct_then_program",
        "complete": True,
        "candidate_d": [[9]],
        "candidate_a": [[1]],
        "candidate_c": [[3]],
        "verified": True,
        "rounds": [
            {"round": 1, "phase": "direct", "model_grid": [[9]], "usage": {"completion_tokens": 10}},
            round_receipt(2, [[1]], True, 20, phase="program"),
        ],
    }
    run = write_run(tmp_path / "run", [rec], manifest={"targets": [["one", 0]], "args": {"mode": rec["mode"]}})
    result = analyze.analyze(run, TASKS, SOLUTIONS, base_run(tmp_path), base_cap=20)
    candidates = result["observed_matched"]["candidates"]
    assert candidates["D"]["correct"] == candidates["attempt_1"]["correct"] == 0
    assert candidates["attempt_2"]["correct"] == candidates["policy_top2"]["correct"] == 1
    assert result["agreement"]["A_D"]["disagree"] == 1


def test_unreturned_request_usage_is_censored_even_with_done_receipt(tmp_path):
    rec = {
        "task": "one",
        "test_index": 0,
        "complete": False,
        "candidate_b": [[1]],
        "rounds": [round_receipt(1, [[1]], False, 10)],
    }
    run = write_run(tmp_path / "run", [rec], manifest={"targets": [["one", 0]]})
    (run / "DONE.json").write_text('{"seconds": 100}')
    (run / "requests.jsonl").write_text(json.dumps({"task": "one", "test_index": 0, "round": 2}) + "\n")
    result = analyze.analyze(run, TASKS, SOLUTIONS, base_run(tmp_path), base_cap=20)
    assert result["tokens_and_rounds"]["requests_without_returned_usage"] == 1
    assert result["tokens_and_rounds"]["cost_is_censored"]
    assert not result["coverage"]["full_panel_terminal"] and not result["completed_matched"]["outputs"]
    assert result["observed_matched"]["candidates"]["B"]["correct"] == 1


def test_null_policies_do_not_score_submission_placeholder(tmp_path):
    rec = {
        "task": "missing",
        "test_index": 0,
        "complete": True,
        "candidate_a": None,
        "candidate_b": None,
        "rounds": [round_receipt(1, None, False, 10)],
    }
    run = write_run(
        tmp_path / "run",
        [rec],
        {"missing": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
        manifest={"targets": [["missing", 0]]},
    )
    result = analyze.analyze(run, TASKS, SOLUTIONS, base_run(tmp_path), base_cap=20)
    assert result["observed_matched"]["candidates"]["policy_top2"]["correct"] == 0


def test_reused_verified_source_is_classified_from_origin_round():
    source = {
        "task": "one",
        "test_index": 0,
        "verified": True,
        "candidate_a": [[1]],
        "rounds": [round_receipt(1, [[1]], True, 10)],
        "candidate_a_source": {"round": 1, "test_index": 0},
    }
    reused = copy.deepcopy(source)
    reused.update(test_index=1, candidate_a=[[2]], rounds=[round_receipt(1, [[9]], False, 10)])
    results = analyze.precision_checks({("one", 0): source, ("one", 1): reused}, {"one": [[[1]], [[2]]]})
    assert results["test_precision"]["verified_initial"]["outputs"] == 2


def test_rejects_extra_outputs_and_legacy_targets_without_manifest_entries(tmp_path):
    rec = {"task": "two", "test_index": 0, "rounds": []}
    run = write_run(tmp_path / "run", [rec], manifest={"targets": [["one", 0]]})
    base = base_run(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        analyze.analyze(run, TASKS, SOLUTIONS, base)
    (run / "run_manifest.json").write_text('{"args": {"targets": "/remote/targets.json"}}')
    with pytest.raises(ValueError, match="explicit --targets"):
        analyze.analyze(run, TASKS, SOLUTIONS, base)
    with pytest.raises(ValueError, match="Duplicate target"):
        analyze.analyze(run, TASKS, SOLUTIONS, base, targets=[["two", 0], ["two", 0]])
    with pytest.raises(ValueError, match="Missing required"):
        analyze.analyze(tmp_path / "not_started", TASKS, SOLUTIONS, base)
    with pytest.raises(ValueError, match="Stored policy"):
        analyze.candidate_grids({"candidate_a": [[1]], "attempt_1": [[9]]})


def test_rejects_non_monotonic_snapshot():
    with pytest.raises(ValueError, match="Non-monotonic"):
        analyze.latest_records(
            [{"task": "one", "test_index": 0, "rounds": [{}, {}]}, {"task": "one", "test_index": 0, "rounds": [{}]}]
        )
