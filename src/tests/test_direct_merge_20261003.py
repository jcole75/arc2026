"""Unit test for the direct-phase merge used by the direct+KGMon notebooks (pure functions from the builder)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import create_direct_kgmon_fallback_20261003 as builder  # noqa: E402


def _load():
    ns = {"json": json}
    # Grid validators come from the notebook run cell; mirror them here.
    def _valid_grid(grid):
        if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
            return False
        width = len(grid[0]) if isinstance(grid[0], list) else 0
        return 1 <= width <= 30 and all(isinstance(r, list) and len(r) == width
                                        and all(type(v) is int and 0 <= v <= 9 for v in r) for r in grid)
    ns["_valid_grid"] = _valid_grid
    ns["_valid_submission"] = lambda sub, ch: all(len(sub[t]) == len(ch[t]["test"]) and all(
        _valid_grid(r["attempt_1"]) and _valid_grid(r["attempt_2"]) for r in sub[t]) for t in ch)
    source = builder.DIRECT_PHASE.split("\ndef run_direct_phase(")[0]
    exec(source, ns)
    return ns


def test_targets_and_merge():
    ns = _load()
    ch = {"a": {"test": [{}, {}]}, "b": {"test": [{}]}, "c": {"test": [{}]}}
    jobs = [{"task_id": "a", "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"], "replaceable_slots": []},
                                          {"test_index": 1, "empty_slots": [], "replaceable_slots": ["attempt_2"]}]},
            {"task_id": "b", "queries": [{"test_index": 0, "empty_slots": ["attempt_2"], "replaceable_slots": []}]},
            {"task_id": "c", "queries": [{"test_index": 0, "empty_slots": [], "replaceable_slots": ["attempt_2"]}]}]
    targets = ns["_direct_targets"](jobs, ["b", "a"])
    assert [t["task_id"] for t in targets] == ["b", "a", "a", "c"]  # hole order first, then remaining jobs
    g = lambda v: [[v, v], [v, v]]
    primary = {"a": [{"attempt_1": [[0]], "attempt_2": [[0]]}, {"attempt_1": g(1), "attempt_2": g(2)}],
               "b": [{"attempt_1": g(3), "attempt_2": [[0]]}], "c": [{"attempt_1": g(5), "attempt_2": g(6)}]}
    direct = {"a": [{"attempt_1": g(7), "attempt_2": g(8)}, {"attempt_1": g(1), "attempt_2": g(9)}],
              "b": [{"attempt_1": [[1, 2], [3]], "attempt_2": g(3)}],  # invalid grid, then a duplicate of attempt 1
              "c": [{"attempt_1": g(6), "attempt_2": [[0]]}]}  # equals NVARC attempt 2 already
    merged, filled, replaced = ns["_merge_direct"](primary, direct, targets, ch)
    assert merged["a"][0] == {"attempt_1": g(7), "attempt_2": g(8)}, merged["a"][0]  # both holes filled, distinct
    assert merged["a"][1] == {"attempt_1": g(1), "attempt_2": g(9)}  # a1 duplicate skipped, a2 replaced by the second answer
    assert merged["b"][0] == {"attempt_1": g(3), "attempt_2": [[0]]}  # invalid and duplicate answers never fill a slot
    assert merged["c"][0] == {"attempt_1": g(5), "attempt_2": g(6)}  # unchanged: direct answer already present
    assert (filled, replaced) == (2, 1)
    assert primary["a"][0]["attempt_1"] == [[0]]  # input not mutated
    assert ns["_direct_answers"](None, 0) == [] and ns["_direct_answers"]([{}], 3) == []


if __name__ == "__main__":
    test_targets_and_merge()
    print("ok")
