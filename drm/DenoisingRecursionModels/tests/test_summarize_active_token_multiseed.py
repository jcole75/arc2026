from scripts.summarize_active_token_multiseed import hierarchical_bootstrap


def test_hierarchical_bootstrap_is_deterministic_and_preserves_mean():
    deltas = [[-2.0, 0.0], [1.0, 3.0], [-1.0, -1.0]]
    first = hierarchical_bootstrap(deltas, samples=1_000, seed=7)
    second = hierarchical_bootstrap(deltas, samples=1_000, seed=7)

    assert first == second
    assert first["mean_delta"] == 0.0
    assert first["95_interval"][0] < 0 < first["95_interval"][1]
    assert 0.0 < first["probability_positive"] < 1.0
