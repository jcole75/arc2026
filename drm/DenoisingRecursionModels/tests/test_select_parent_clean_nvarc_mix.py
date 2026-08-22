from scripts.select_parent_clean_nvarc_mix import select


def _pair(seed: int, *, cell_gain: float, loss_gain: float, exact_gain: bool = False):
    return {
        "training_seed": seed,
        "exact_improved": exact_gain,
        "exact_not_worse": True,
        "cell_accuracy_gain": cell_gain,
        "lm_loss_gain": loss_gain,
    }


def test_promotes_only_consistent_material_dense_gain() -> None:
    result = select([_pair(1, cell_gain=0.02, loss_gain=0.01), _pair(2, cell_gain=0.015, loss_gain=0.0)])
    assert result["original_nvarc_promoted"] is True
    assert result["data_paths"][1] == "nvarc_original_parent_clean"
    assert result["data_sampling_weights"] == [0.718274, 0.001726, 0.135, 0.045, 0.1]


def test_rejects_one_seed_dense_gain() -> None:
    result = select([_pair(1, cell_gain=0.02, loss_gain=0.01), _pair(2, cell_gain=0.009, loss_gain=0.01)])
    assert result["original_nvarc_promoted"] is False
    assert result["data_paths"] == ["nvarc_v2", "arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"]
    assert result["data_sampling_weights"] == [0.72, 0.135, 0.045, 0.1]


def test_two_seed_exact_gain_can_promote_without_dense_gate() -> None:
    result = select(
        [
            _pair(1, cell_gain=-0.01, loss_gain=-0.1, exact_gain=True),
            _pair(2, cell_gain=-0.01, loss_gain=-0.1, exact_gain=True),
        ]
    )
    assert result["original_nvarc_promoted"] is True
