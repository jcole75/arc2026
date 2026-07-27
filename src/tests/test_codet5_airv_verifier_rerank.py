from scripts.rerank_codet5_airv_with_verifier import (
    order_candidates,
    score_control_first_verifier_second,
)


def test_verifier_can_promote_low_vote_candidate():
    counts = {str([[0]]): 10, str([[1]]): 1}
    logits = {str([[0]]): -2.0, str([[1]]): 2.0}
    assert order_candidates(counts, logits, "verifier")[0] == str([[1]])
    assert order_candidates(counts, logits, "vote")[0] == str([[0]])


def test_control_first_policy_preserves_first_slot_and_adds_verifier_candidate():
    control = {"task_1_0": [str([[0]]), str([[2]])]}
    verifier = {"task_1_0": [str([[1]]), str([[0]])]}
    result = score_control_first_verifier_second(control, verifier, {"task_1": [[[1]]]})
    assert result == {"top1": 0, "top2": 1}
