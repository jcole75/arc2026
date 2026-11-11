"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Tests for arc2/synth_hardset: every enabled family passes its gate on the real puzzle, the
  rejected readings really fail it (so the gate means something), generated tasks meet the contract
  and show their trap, and the leakage index catches every eval task and no generated sample.
  Run: python3 -m pytest arc2/synth_hardset -q   (needs the 120 eval JSONs; see common.eval_dir)
SRP/DRY check: Pass - exercises the package's own modules only.
"""
from __future__ import annotations

import numpy as np
import pytest

from .common import load_eval_task, verify_task
from .families import ENABLED
from .families import marble_maze, onion_rooms
from .gate import gate_all
from .leakage import EvalIndex


def test_every_family_passes_its_gate():
    for name, r in gate_all().items():
        assert r["passed"], (name, r["pairs"])


def test_wrong_readings_fail_the_real_puzzles():
    mm = load_eval_task("88e364bc")
    pairs = mm["train"] + mm["test"]
    assert not all(marble_maze.slide_all(p["input"], "none") == p["output"] for p in pairs)
    onion = load_eval_task("13e47133")
    assert not any(onion_rooms.paint(p["input"], "clamp") == p["output"] for p in onion["train"] + onion["test"])


@pytest.mark.parametrize("name", sorted(ENABLED))
def test_generated_tasks_meet_contract_and_show_trap(name):
    fam = ENABLED[name]
    rng = np.random.default_rng(1234)
    index = EvalIndex()
    built = 0
    for _ in range(12):
        params = fam.sample_params(rng)
        try:
            task = fam.generate(rng, params)
        except RuntimeError:
            continue
        assert verify_task(task, fam.solve) == []
        assert fam.dial_flip_differs(task, params)
        assert index.check(task) == []
        built += 1
    assert built >= 8


def test_leakage_index_catches_every_eval_task():
    from .common import load_all_eval
    index = EvalIndex()
    assert all(index.check(t) for t in load_all_eval().values())
