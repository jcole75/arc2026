import pytest

from scripts.rlvr_harness_adaptation_update import (
    backend_audit_usable,
    reward_advantages,
    selected_generation_tokens,
    validate_optimizer_receipt,
    gradient_preflight,
)


def test_reward_advantages_filters_invalid_siblings_and_centers():
    rewards, advantages = reward_advantages({"episodes": [
        {"valid": True, "reward": 0.2},
        {"valid": False},
        {"valid": True, "reward": 0.8},
    ]})
    assert rewards == [0.2, 0.8]
    assert advantages == pytest.approx([-0.3, 0.3])


def test_reward_advantages_requires_two_valid_siblings():
    with pytest.raises(ValueError, match="at least two"):
        reward_advantages({"episodes": [{"valid": True, "reward": 1.0}]})


def test_backend_gate_allows_rare_bounded_numerical_tail():
    assert backend_audit_usable({
        "mean_abs": 0.0116,
        "p99_abs": 0.1238,
        "max_abs": 1.205,
        "max_positive": 1.205,
        "fraction_upper_capped": 1 / 42917,
        "fraction_abs_gt_one": 1 / 42917,
    })


@pytest.mark.parametrize("field,value", [
    ("mean_abs", 0.051),
    ("p99_abs", 0.301),
    ("max_positive", 2.001),
    ("fraction_upper_capped", 0.0011),
    ("fraction_abs_gt_one", 0.0011),
])
def test_backend_gate_rejects_broad_or_unbounded_mismatch(field, value):
    audit = {
        "mean_abs": 0.01,
        "p99_abs": 0.10,
        "max_abs": 1.20,
        "max_positive": 1.20,
        "fraction_upper_capped": 0.0001,
        "fraction_abs_gt_one": 0.0001,
    }
    audit[field] = value
    assert not backend_audit_usable(audit)


def test_backend_gate_allows_rare_negative_outlier():
    assert backend_audit_usable({
        "mean_abs": 0.0082,
        "p99_abs": 0.118,
        "max_abs": 2.25,
        "max_positive": 0.46,
        "fraction_upper_capped": 0.0,
        "fraction_abs_gt_one": 1.2e-5,
    })


def test_selected_generation_tokens_keeps_exact_prefix_within_bound():
    request = {"prompt_token_ids": list(range(12)), "gen_token_ids": list(range(10))}
    assert selected_generation_tokens(request, 20) == 8
    assert selected_generation_tokens(request, 22) == 10


def test_selected_generation_tokens_skips_request_when_prompt_fills_bound():
    request = {"prompt_token_ids": list(range(20)), "gen_token_ids": [1, 2]}
    assert selected_generation_tokens(request, 20) == 0


def test_selected_generation_tokens_rejects_nonpositive_bound():
    request = {"prompt_token_ids": [1], "gen_token_ids": [2]}
    with pytest.raises(ValueError, match="positive"):
        selected_generation_tokens(request, 0)


def test_optimizer_receipt_accepts_legacy_verified_checkpoint():
    validate_optimizer_receipt({"updates": 63}, adapter_sha="abc",
                               receipt={"adapter_sha256": "abc", "optimizer_updates": 63})


@pytest.mark.parametrize("state,receipt", [
    ({"updates": 63, "adapter_sha256": "wrong"}, None),
    ({"updates": 63}, None),
    ({"updates": 62, "adapter_sha256": "abc"}, {"optimizer_updates": 63}),
])
def test_optimizer_receipt_rejects_crossed_or_unbound_checkpoints(state, receipt):
    with pytest.raises(ValueError):
        validate_optimizer_receipt(state, adapter_sha="abc", receipt=receipt)


def test_backend_audit_rejects_nonfinite_signed_logprobs():
    assert not backend_audit_usable({"signed_mean": float("nan")})


def test_full_gradient_preflight_rejects_late_action_loss():
    episodes = [{"episode_id": "e0", "requests": [
        {"prompt_token_ids": [1] * 20, "gen_token_ids": [2, 3], "gen_logprobs": [-1, -1]}]}]
    with pytest.raises(ValueError, match="full gradient coverage required"):
        gradient_preflight(episodes, 20)
    legacy = gradient_preflight(episodes, 20, allow_prefix=True)
    assert legacy["dropped_tokens"] == 2
    complete = gradient_preflight(episodes, 22)
    assert complete["dropped_tokens"] == 0
    assert complete["requests"][0]["selected_tokens"] == 2


def test_gradient_preflight_checks_capture_even_for_dropped_requests():
    episodes = [{"episode_id": "e", "requests": [
        {"prompt_token_ids": [1] * 20, "gen_token_ids": [2, 3], "gen_logprobs": [-1]}]}]
    with pytest.raises(ValueError, match="cardinality"):
        gradient_preflight(episodes, 20, allow_prefix=True)
