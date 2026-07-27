from scripts.analyze_codet5_grpo_candidate_ensemble import (
    evaluate_ranking,
    evaluate_slot_policy,
    ranked_candidates,
)


def _pool(rows):
    return {"task_1_0": rows}


def test_sum_votes_promotes_cross_checkpoint_agreement():
    correct, wrong_a, wrong_b = str([[1]]), str([[2]]), str([[3]])
    pools = {
        "control": _pool({wrong_a: 10, correct: 8, wrong_b: 0}),
        "rl_250": _pool({wrong_b: 10, correct: 8, wrong_a: 0}),
    }
    ranked = ranked_candidates(pools, ("control", "rl_250"), "task_1_0", "sum_votes")
    assert ranked[0] == correct


def test_evaluation_reports_top_two_and_union_oracle():
    correct, wrong_a, wrong_b = str([[1]]), str([[2]]), str([[3]])
    pools = {
        "control": _pool({wrong_a: 10, correct: 8}),
        "rl_250": _pool({wrong_b: 10, correct: 8}),
    }
    row = evaluate_ranking(
        pools,
        ("control", "rl_250"),
        {"task_1": [[[1]]]},
        "sum_votes",
    )
    assert row["top1"] == 1
    assert row["top2"] == 1
    assert row["oracle"] == 1
    assert row["mean_correct_rank"] == 1


def test_fixed_slot_policy_advances_past_duplicate():
    correct, shared, fallback = str([[1]]), str([[2]]), str([[3]])
    pools = {
        "control": _pool({shared: 10, correct: 8}),
        "rl_250": _pool({fallback: 12, shared: 10, correct: 8}),
    }
    row = evaluate_slot_policy(
        pools,
        ("control", 1),
        ("rl_250", 2),
        {"task_1": [[[1]]]},
    )
    # Requested rl_250@2 duplicates control@1, so the policy advances to rank 3.
    assert row["top1"] == 0
    assert row["top2"] == 1
