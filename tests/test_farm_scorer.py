"""Idea-farm scorer: pairing, infra drops, incomplete blocks, and the permutation null's calibration."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import farm_scorer as fs  # noqa: E402


def rows_for(block, arm, correct, status="ok", n=1, retry=0):
    return [{"block_id": block, "arm": arm, "task_id": f"t{block}", "test_index": j, "correct": c, "status": status,
             "n_outputs": n, "retry_index": retry} for j, c in enumerate(correct)]


def sim(p_base, p_idea, blocks, seed, arms=("idea",)):
    rng = random.Random(seed)
    rows = []
    for b in range(blocks):
        p_task = rng.random()  # tasks differ a lot in difficulty
        rows += rows_for(b, "baseline", [rng.random() < p_task * p_base * 2])
        for a in arms:
            p = p_idea if a == "idea" else p_base
            rows += rows_for(b, a, [rng.random() < p_task * p * 2])
    return rows


def test_infra_failed_block_drops_for_every_arm():
    rows = rows_for(0, "baseline", [True]) + rows_for(0, "idea", [False], status="infra_failed")
    rows += rows_for(1, "baseline", [False]) + rows_for(1, "idea", [True])
    rep = fs.score(rows, permutations=200)
    assert rep["blocks_dropped_infra"] == 1
    assert rep["arms"]["idea"]["blocks"] == 1 and rep["arms"]["idea"]["wins"] == 1


def test_timeout_counts_as_incorrect_not_dropped():
    rows = rows_for(0, "baseline", [True]) + rows_for(0, "idea", [False], status="timeout")
    rep = fs.score(rows, permutations=200)
    assert rep["arms"]["idea"]["blocks"] == 1 and rep["arms"]["idea"]["losses"] == 1


def test_incomplete_block_is_skipped_until_all_outputs_land():
    rows = rows_for(0, "baseline", [True, True], n=2) + rows_for(0, "idea", [True], n=2)
    rep = fs.score(rows, permutations=200)
    assert rep["arms"]["idea"]["blocks"] == 0 and rep["arms"]["idea"]["skipped_incomplete"] == 1


def test_latest_retry_wins():
    rows = rows_for(0, "baseline", [False]) + rows_for(0, "idea", [False], retry=0) + rows_for(0, "idea", [True], retry=1)
    rep = fs.score(rows, permutations=200)
    assert rep["arms"]["idea"]["wins"] == 1


def test_real_gain_becomes_candidate_and_harm_retires():
    good = fs.score(sim(0.3, 0.45, 300, seed=1), permutations=2000)["arms"]["idea"]
    bad = fs.score(sim(0.4, 0.2, 60, seed=2), permutations=2000)["arms"]["idea"]
    assert good["verdict"] == "candidate", good
    assert bad["verdict"] == "retire", bad


def test_do_nothing_arm_is_calibrated():
    """Over many simulated farms with no true effect, the do-nothing arm reads as a candidate about 10% of the time
    (the CANDIDATE_PCT bar), not more."""
    hits = 0
    runs = 60
    for s in range(runs):
        rep = fs.score(sim(0.35, 0.35, 60, seed=100 + s, arms=("noop",)), permutations=500, seed=s)
        hits += rep["arms"]["noop"]["verdict"] == "candidate"
    assert hits / runs <= 0.2, hits


def test_verdicts_only_at_fixed_looks():
    rep = fs.score(sim(0.3, 0.6, 39, seed=3), permutations=500)["arms"]["idea"]
    assert rep["look_blocks"] == 20 and rep["verdict"] == "running"  # 39 blocks: the 40-block look hasn't come


def test_arm_that_crashes_the_server_is_flagged():
    rows = []
    for b in range(30):
        rows += rows_for(b, "baseline", [True]) + rows_for(b, "idea", [True])
    for b in range(30, 34):
        rows += rows_for(b, "baseline", [True]) + rows_for(b, "idea", [False], status="infra_retry")
    rep = fs.score(rows, permutations=200)
    assert rep["arms"]["idea"]["infra_failed_jobs"] == 4 and rep["arms"]["idea"]["infra_suspect"] is True
    assert rep["baseline"]["infra_failed_jobs"] == 0


def test_noop_outside_band_raises_calibration_warning():
    rows = []
    for b in range(40):  # a "do-nothing" arm that always wins means a biased setup
        rows += rows_for(b, "baseline", [False]) + rows_for(b, "noop", [True])
    assert fs.score(rows, permutations=500)["calibration_warning"] is True
