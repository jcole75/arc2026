"""C18: CPU-only HTTP mocks; non-square frames, color inversion and conversation history."""

import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest
from scripts import direct_arm as direct

from test_answer_repair import mock_server, response


ROOT = Path(__file__).resolve().parents[1]
GRID = [[0, 1, 2], [3, 4, 5]]
TRANSFORMED = {
    "none": GRID,
    "rot90": [[2, 5], [1, 4], [0, 3]],
    "rot180": [[5, 4, 3], [2, 1, 0]],
    "rot270": [[3, 0], [4, 1], [5, 2]],
    "flip_h": [[2, 1, 0], [5, 4, 3]],
    "flip_v": [[3, 4, 5], [0, 1, 2]],
    "transpose": [[0, 3], [1, 4], [2, 5]],
}


def run_direct(tmp_path, url, *flags, tests=None):
    challenge = tmp_path / "challenges.json"
    challenge.write_text(json.dumps({"fixture": {
        "train": [{"input": GRID, "output": [[6, 7, 8, 9]]}],
        "test": [{"input": grid} for grid in (tests or [GRID])],
    }}))
    out = tmp_path / "run"
    proc = subprocess.run([
        sys.executable, str(ROOT / "scripts/direct_arm.py"),
        "--challenges", str(challenge), "--out", str(out), "--base-url", url,
        "--model", "mock", "--concurrency", "1", "--save-traces", *flags,
    ], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    return out, rows, json.loads((out / "submission.json").read_text())["fixture"]


@pytest.mark.parametrize("augment", direct.AUGMENTS)
def test_non_square_roundtrip_and_mock_artifacts(tmp_path, augment):
    frame = direct.GridFrame(augment)
    raw = TRANSFORMED[augment]
    assert frame.forward(GRID) == raw
    assert frame.inverse(raw) == GRID
    assert GRID == [[0, 1, 2], [3, 4, 5]]  # source is never mutated
    with mock_server([response(json.dumps(raw))]) as (url, requests):
        out, rows, sub = run_direct(tmp_path, url, "--augment", augment)
        prompt = requests[0][1]["messages"][0]["content"]
        assert json.dumps(raw) in prompt
        assert json.dumps(frame.forward([[6, 7, 8, 9]])) in prompt
    assert rows[0]["raw_grid"] == raw and rows[0]["grid"] == GRID
    assert rows[0]["augment"] == augment and rows[0]["color_perm_seed"] is None
    assert sub[0] == {"attempt_1": GRID, "attempt_2": [[0]]}
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["augment"] == augment and manifest["targets"] == [["fixture", 0]]


@pytest.mark.parametrize("augment", direct.AUGMENTS)
def test_color_permutation_roundtrips_all_colors_in_each_frame(augment):
    original = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    frame = direct.GridFrame(augment, 20261013)
    palette = frame.metadata()["color_perm"]
    assert palette[0] == 0 and sorted(palette[1:]) == list(range(1, 10))
    assert palette != list(range(10))
    assert direct.GridFrame(augment, 20261013).metadata() == frame.metadata()
    assert frame.inverse(frame.forward(original)) == original
    assert frame.inverse(None) is None


def test_chain_rot90_repair_and_followup_stay_in_augmented_frame(tmp_path):
    frame = direct.GridFrame("rot90", 42)
    alternative = [[5, 4, 3], [2, 1, 0]]
    next_input = [[9, 8, 7, 6]]
    raw, alt, next_raw = map(frame.forward, (GRID, alternative, next_input))
    with mock_server([
        response(), response(json.dumps(raw)), response(json.dumps(alt)),
        response(json.dumps(next_raw)), response(json.dumps(raw)),
    ]) as (url, requests):
        out, rows, sub = run_direct(
            tmp_path, url, "--augment", "rot90", "--color-perm", "42", "--chain-tests",
            "--second-guess", "--effort", "low", "--repair-on-eos", "--seed-base", "20261014",
            tests=[GRID, next_input],
        )
        assert len(requests) == 5
        assert requests[0][1]["seed"] == 20261014
        assert requests[1][1]["seed"] == 20261014
        assert requests[2][1]["seed"] == 20261514
        assert requests[1][1]["messages"][0] == requests[0][1]["messages"][0]
        followup_history = requests[2][1]["messages"]
        chain_history = requests[3][1]["messages"]
        assert followup_history[1]["content"] == json.dumps(raw)
        assert chain_history[1]["content"] == json.dumps(raw)
        assert "Reasoned answer." in chain_history[1]["reasoning_content"]
        assert json.dumps(next_raw) in chain_history[-1]["content"]
        assert json.dumps(alt) not in json.dumps(chain_history)  # alternative is not chain history
    assert sub[0] == {"attempt_1": GRID, "attempt_2": alternative}
    assert sub[1] == {"attempt_1": next_input, "attempt_2": GRID}
    row = rows[0]
    assert row["repair_raw_grid"] == raw and row["repair_grid"] == GRID
    assert row["raw_grid"] == raw and row["grid"] == GRID
    assert row["usage"]["completion_tokens"] == 40
    with gzip.open(out / "traces_repaired/fixture_0_a1.json.gz", "rt") as stream:
        trace = json.load(stream)
    assert trace["raw_grid"] == raw and trace["inverted_grid"] == GRID
    assert all(row["augment"] == "rot90" and row["color_perm_seed"] == 42 for row in rows)


def test_joint_and_two_answer_candidates_are_all_inverted(tmp_path):
    frame = direct.GridFrame("transpose", 7)
    other = [[9, 8, 7, 6]]
    raw, raw2 = frame.forward(GRID), frame.forward(other)
    joint_dir = tmp_path / "joint"
    joint_dir.mkdir()
    with mock_server([response(f"Test Output 1:\n{json.dumps(raw)}\nTest Output 2:\n{json.dumps(raw2)}")]) as (url, _):
        _, rows, sub = run_direct(joint_dir, url, "--augment", "transpose", "--color-perm", "7",
                                  "--joint-tests", tests=[GRID, other])
    assert rows[0]["raw_grid"] == {"0": raw, "1": raw2}
    assert rows[0]["grid"] == {"0": GRID, "1": other}
    assert [slot["attempt_1"] for slot in sub] == [GRID, other]
    two_dir = tmp_path / "two"
    two_dir.mkdir()
    with mock_server([response(f"Answer 1:\n{json.dumps(raw)}\nAnswer 2:\n{json.dumps(raw2)}")]) as (url, _):
        _, rows, sub = run_direct(two_dir, url, "--augment", "transpose", "--color-perm", "7", "--two-answers")
    assert rows[0]["raw_grid_2"] == raw2 and rows[0]["grid_2"] == other
    assert sub[0] == {"attempt_1": GRID, "attempt_2": other}


def test_digit_rendering_and_unparsed_records(tmp_path):
    with mock_server([response("25\n14\n03")]) as (url, requests):
        _, rows, sub = run_direct(tmp_path, url, "--augment", "rot90", "--grid-format", "digits")
        assert "25\n14\n03" in requests[0][1]["messages"][0]["content"]
    assert rows[0]["grid"] == GRID and sub[0]["attempt_1"] == GRID
    missing = tmp_path / "missing"
    missing.mkdir()
    with mock_server([response("")]) as (url, _):
        _, rows, sub = run_direct(missing, url, "--augment", "rot90")
    assert rows[0]["raw_grid"] is None and rows[0]["grid"] is None
    assert sub[0]["attempt_1"] == [[0]] and not rows[0]["parsed"]
