"""C16 fixtures: real subprocess verifier, local mock server, no model or GPU."""

import copy
import gzip
import json
import subprocess
import sys

import pytest
from scripts import program_arm as arm
from tests.test_program_arm import IDENTITY, ROOT, TASK, WRONG, mock_server, response, run_cli


HELDOUT_TASK = {"train": [*TASK["train"], {"input": [[7]], "output": [[8]]}], "test": TASK["test"]}
CORRECT_HELDOUT = "def transform(grid):\n    return [[8]] if grid == [[7]] else [row[:] for row in grid]"


def direct_response(grid="[[2]]", **kwargs):
    value = response(**kwargs)
    value["choices"][0]["message"]["content"] = grid
    return value


def test_v2_first_request_is_exact_direct_arm_request_and_preserves_d(tmp_path):
    replies = [direct_response(), response(WRONG), response(IDENTITY, "[[9]]", tokens=30)]
    with mock_server(replies) as (url, requests):
        out, records = run_cli(tmp_path, url, extra=("--mode", "direct_then_program"))
    assert requests[0] == {
        "model": "mock-27b",
        "messages": [
            {
                "role": "user",
                "content": arm.direct.build_prompt((ROOT / "scripts/arcprize_system_prompt.txt").read_text(), TASK, 0),
            }
        ],
        "max_tokens": 102400,
        "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        "seed": 20261013,
    }
    assert [r["max_tokens"] for r in requests] == [102400, 24576, 24576]
    assert requests[1]["messages"][1]["reasoning_content"] == "Retained reasoning for this round."
    assert "rule you used" in requests[1]["messages"][-1]["content"]
    assert "mismatching cells: 1" in requests[2]["messages"][-1]["content"]
    assert all(
        "thinking_token_budget" not in r and r["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
        for r in requests
    )
    final = records[-1]
    assert final["candidate_d"] == final["candidate_a"] == [[2]] and final["candidate_c"] == [[9]]
    assert final["program_direct_agree"] and final["attempt_1_source"] == "D"
    assert final["attempt_2_source"] == "C" and final["usage"]["completion_tokens"] == 70
    assert json.loads((out / "submission.json").read_text())["fixture"][0] == {
        "attempt_1": [[2]],
        "attempt_2": [[9]],
    }
    with gzip.open(out / "traces/fixture_0_a1_r1.json.gz", "rt") as fh:
        assert json.load(fh)["program"] is None
    assert records[0]["candidate_d"] == [[2]] and not records[0]["complete"]


@pytest.mark.parametrize(
    "d,a,c,verified,second,source",
    [
        ([[9]], [[2]], [[3]], True, [[2]], "A"),
        ([[2]], [[2]], [[3]], True, [[3]], "C"),
        ([[2]], None, [[3]], False, [[3]], "C"),
        ([[2]], None, [[2]], False, None, None),
        ([[2]], [[9]], [[3]], False, [[3]], "C"),
        ([[2]], [[2]], None, True, None, None),
    ],
)
def test_v2_policy_fields(d, a, c, verified, second, source):
    policy = arm.policy_fields(
        {"mode": "direct_then_program", "candidate_d": d, "candidate_a": a, "candidate_c": c, "verified": verified}
    )
    assert policy == {"attempt_1": d, "attempt_2": second, "attempt_1_source": "D", "attempt_2_source": source}


def test_v2_chain_direct_history_excludes_program_and_feedback(tmp_path):
    task = copy.deepcopy(TASK)
    task["test"].append({"input": [[4]]})
    with mock_server([direct_response(), response(), direct_response("[[4]]"), response(grid="[[4]]")]) as (
        url,
        requests,
    ):
        _, records = run_cli(tmp_path, url, task, ("--mode", "direct_then_program", "--chain-tests"))
    second = requests[2]
    assert len(requests) == 4 and len(second["messages"]) == 3
    assert second["messages"][1]["content"] == "[[2]]"
    assert second["messages"][-1]["content"] == (
        "Now apply the same transformation to this new test input.\n\n--Test Input--\n[[4]]"
        "\n--End of Test Input--\n\nYour response:"
    )
    assert "transform(grid" not in json.dumps(second["messages"])
    assert records[-1]["candidate_d"] == [[4]] and records[-1]["program_direct_agree"]


def test_v2_failed_repair_still_keeps_corrected_grid(tmp_path):
    with mock_server([direct_response(), response(WRONG), response(WRONG, "[[9]]")]) as (url, requests):
        _, records = run_cli(tmp_path, url, extra=("--mode", "direct_then_program"))
    assert len(requests) == 3 and not records[-1]["verified"]
    assert records[-1]["candidate_a"] is None and records[-1]["attempt_2"] == [[9]]


def test_v1_hides_last_pair_then_reveals_diff_once(tmp_path):
    with mock_server([response(), response(CORRECT_HELDOUT, "[[9]]")]) as (url, requests):
        _, records = run_cli(tmp_path, url, HELDOUT_TASK, ("--mode", "heldout_pair"))
    assert len(requests) == 2 and "[[7]]" not in json.dumps(requests[0]) and "[[8]]" not in json.dumps(requests[0])
    prompt = requests[1]["messages"][-1]["content"]
    assert "withheld" in prompt and "Input:\n[[7]]" in prompt and "Expected:\n[[8]]" in prompt
    assert "mismatching cells: 1" in prompt and "Produced:\n7" in prompt
    first, final = records[0], records[-1]
    assert first["verification"]["visible_train_pass"] and first["verification"]["heldout_pass"] is False
    assert first["candidate_a"] is None and first["heldout_initial_check"]["blind"]
    assert final["verification"]["heldout_pass"] and not final["verification"]["heldout"]["blind"]
    assert final["heldout_initial_check"]["pass"] is False and final["heldout_revealed"]
    assert final["attempt_1"] == [[2]] and final["attempt_2"] == [[9]]


def test_v1_hidden_check_waits_for_visible_pass(tmp_path):
    with mock_server([response(WRONG), response(CORRECT_HELDOUT)]) as (url, requests):
        _, records = run_cli(tmp_path, url, HELDOUT_TASK, ("--mode", "heldout_pair", "--feedback-rounds", "1"))
    assert len(requests) == 2 and "[[7]]" not in json.dumps(requests)
    assert records[0]["verification"]["heldout"]["checked"] is False
    assert records[-1]["heldout_initial_check"]["pass"] and records[-1]["heldout_initial_check"]["blind"]


def test_v1_has_one_heldout_repair_even_after_visible_repairs(tmp_path):
    with mock_server([response(WRONG), response(), response(CORRECT_HELDOUT)]) as (url, requests):
        _, records = run_cli(tmp_path, url, HELDOUT_TASK, ("--mode", "heldout_pair", "--feedback-rounds", "1"))
    assert len(requests) == 3 and records[-1]["verified"]
    assert "[[7]]" not in json.dumps(requests[1]) and "[[7]]" in json.dumps(requests[2])


def test_v1_stops_after_one_failed_heldout_repair(tmp_path):
    with mock_server([response()]) as (url, requests):
        _, records = run_cli(tmp_path, url, HELDOUT_TASK, ("--mode", "heldout_pair"))
    assert len(requests) == 2 and records[-1]["complete"] and not records[-1]["verified"]


def test_v1_does_not_repair_again_if_heldout_repair_breaks_visible_pairs(tmp_path):
    with mock_server([response(), response(WRONG)]) as (url, requests):
        _, records = run_cli(tmp_path, url, HELDOUT_TASK, ("--mode", "heldout_pair"))
    assert len(requests) == 2 and records[-1]["complete"] and records[-1]["stop_reason"] == "feedback_round_limit"


def test_v1_chain_does_not_count_revealed_pair_as_blind(tmp_path):
    task = copy.deepcopy(HELDOUT_TASK)
    task["test"].append({"input": [[4]]})
    with mock_server([response(), response(CORRECT_HELDOUT), response(CORRECT_HELDOUT, "[[4]]")]) as (url, _):
        _, records = run_cli(tmp_path, url, task, ("--mode", "heldout_pair", "--chain-tests"))
    final = records[-1]
    assert final["test_index"] == 1 and final["heldout_revealed_before_request"]
    assert not final["heldout_initial_check"]["blind"]


@pytest.mark.parametrize("mode", ["direct_then_program", "heldout_pair"])
def test_modes_respect_targets(tmp_path, mode):
    task = copy.deepcopy(TASK)
    task["test"].append({"input": [[4]]})
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps([["fixture", 1]]))
    replies = (
        [direct_response("[[4]]"), response(grid="[[4]]")]
        if mode == "direct_then_program"
        else [response(grid="[[4]]")]
    )
    with mock_server(replies) as (url, _):
        out, records = run_cli(tmp_path, url, task, ("--mode", mode, "--targets", str(targets)))
    assert {r["test_index"] for r in records} == {1}
    assert json.loads((out / "run_manifest.json").read_text())["targets"] == [["fixture", 1, 0]]
    if mode == "heldout_pair":
        assert records[-1]["heldout_index"] is None


def test_diff_shape_and_dot_mask():
    diff = arm.grid_diff([[1, 2], [3, 4]], [[1, 9]])
    assert diff["correct_cells"] == 1 and diff["mismatch_count"] == 3
    assert diff["expected_diff"] == ". 2\n3 4" and diff["produced_diff"] == ". 9\n- -"
    assert diff["mismatch_bbox"] == [0, 0, 1, 1] and not diff["shape_match"]


def test_v2_rejects_more_than_one_repair():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/program_arm.py"),
            "--mode",
            "direct_then_program",
            "--feedback-rounds",
            "2",
            "--sandbox-self-test",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode and "permits one repair" in result.stderr
