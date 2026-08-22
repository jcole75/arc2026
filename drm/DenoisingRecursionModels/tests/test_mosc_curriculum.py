import pytest
import torch

from models.mosc_curriculum import (
    build_grouped_rollout_context,
    build_masked_output_subproblem,
    curriculum_region_kind,
    mixed_answer_guided_hint_mask,
    grouped_masked_subproblem_advantages,
    masked_subproblem_action_coefficients,
    masked_region_rewards,
    sample_hidden_regions,
)


def _rectangular_mask() -> torch.Tensor:
    mask = torch.zeros((2, 25), dtype=torch.bool)
    mask[0].reshape(5, 5)[:3, :4] = True
    mask[1].reshape(5, 5)[1:5, 2:5] = True
    return mask


@pytest.mark.parametrize("kind", ["cell", "patch", "row", "column", "full"])
def test_regions_are_nonempty_and_inside_valid_output(kind: str) -> None:
    valid = _rectangular_mask()
    hidden = sample_hidden_regions(
        valid,
        grid_size=5,
        region_kind=kind,
        patch_cells=4,
        generator=torch.Generator().manual_seed(7),
    )
    assert hidden.shape == valid.shape
    assert hidden.dtype == torch.bool
    assert hidden.any(dim=1).all()
    assert not (hidden & ~valid).any()
    if kind == "cell":
        assert hidden.sum(dim=1).tolist() == [1, 1]
    if kind == "patch":
        assert hidden.sum(dim=1).tolist() == [4, 4]
    if kind == "full":
        assert torch.equal(hidden, valid)


def test_patch_is_four_neighbour_connected() -> None:
    hidden = sample_hidden_regions(
        _rectangular_mask()[:1],
        grid_size=5,
        region_kind="patch",
        patch_cells=7,
        generator=torch.Generator().manual_seed(13),
    )[0].reshape(5, 5)
    coordinates = {tuple(map(int, value)) for value in torch.nonzero(hidden)}
    reached = {next(iter(coordinates))}
    while True:
        expanded = set(reached)
        for row, column in reached:
            expanded.update(
                candidate
                for candidate in (
                    (row - 1, column),
                    (row + 1, column),
                    (row, column - 1),
                    (row, column + 1),
                )
                if candidate in coordinates
            )
        if expanded == reached:
            break
        reached = expanded
    assert reached == coordinates


def test_seeded_region_sampling_is_reproducible() -> None:
    kwargs = dict(
        grid_size=5,
        region_kind="patch",
        patch_cells=6,
    )
    first = sample_hidden_regions(
        _rectangular_mask(),
        generator=torch.Generator().manual_seed(101),
        **kwargs,
    )
    second = sample_hidden_regions(
        _rectangular_mask(),
        generator=torch.Generator().manual_seed(101),
        **kwargs,
    )
    assert torch.equal(first, second)


def test_patch_rejects_a_disconnected_component_that_cannot_meet_quota() -> None:
    valid = torch.tensor([[True, False, False, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="component is smaller"):
        sample_hidden_regions(
            valid,
            grid_size=2,
            region_kind="patch",
            patch_cells=2,
            generator=torch.Generator().manual_seed(1),
        )


def test_subproblem_masks_only_hidden_cells() -> None:
    valid = _rectangular_mask()[:1]
    clean = torch.arange(25).reshape(1, 25)
    result = build_masked_output_subproblem(
        clean,
        valid,
        mask_token_id=99,
        grid_size=5,
        region_kind="row",
        generator=torch.Generator().manual_seed(3),
    )
    assert torch.equal(result.input_tokens[result.hidden_mask], torch.full_like(clean[result.hidden_mask], 99))
    assert torch.equal(result.input_tokens[~result.hidden_mask], clean[~result.hidden_mask])
    assert not (result.hidden_mask & ~valid).any()


def test_full_region_can_include_eos_shape_actions_without_leaking_them() -> None:
    content = torch.tensor([[True, True, False, False]])
    full = torch.tensor([[True, True, True, False]])
    clean = torch.tensor([[2, 4, 1, 0]])
    partial = build_masked_output_subproblem(
        clean,
        content,
        mask_token_id=12,
        grid_size=2,
        region_kind="cell",
        full_region_mask=full,
        generator=torch.Generator().manual_seed(1),
    )
    final = build_masked_output_subproblem(
        clean,
        content,
        mask_token_id=12,
        grid_size=2,
        region_kind="full",
        full_region_mask=full,
    )
    assert partial.hidden_mask[0, 2].item() is False
    assert partial.input_tokens[0, 2].item() == 1
    assert torch.equal(final.hidden_mask, full)
    assert final.input_tokens.tolist() == [[12, 12, 12, 0]]


def test_rewards_ignore_revealed_cells_and_score_hidden_cells() -> None:
    targets = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    predictions = torch.tensor([[9, 2, 3, 8], [9, 2, 0, 8]])
    hidden = torch.tensor([[False, True, True, False], [False, True, True, False]])
    exact, cell = masked_region_rewards(predictions, targets, hidden)
    assert exact.tolist() == [1.0, 0.0]
    assert cell.tolist() == [1.0, 0.5]


@pytest.mark.parametrize(
    "valid,grid_size,kind,patch_cells,error",
    [
        (torch.ones((1, 4), dtype=torch.int64), 2, "cell", 1, "boolean"),
        (torch.ones((1, 4), dtype=torch.bool), 3, "cell", 1, "grid_size"),
        (torch.zeros((1, 4), dtype=torch.bool), 2, "cell", 1, "at least one"),
        (torch.ones((1, 4), dtype=torch.bool), 2, "bad", 1, "unsupported"),
        (torch.ones((1, 4), dtype=torch.bool), 2, "patch", 0, "positive"),
    ],
)
def test_invalid_region_contracts_fail(valid, grid_size, kind, patch_cells, error) -> None:
    with pytest.raises(ValueError, match=error):
        sample_hidden_regions(
            valid,
            grid_size=grid_size,
            region_kind=kind,
            patch_cells=patch_cells,
        )


def test_empty_reward_region_fails() -> None:
    with pytest.raises(ValueError, match="at least one"):
        masked_region_rewards(
            torch.zeros((1, 4), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.bool),
        )


def test_group_advantages_require_identical_context_and_region() -> None:
    rewards = torch.tensor([0.0, 1.0, 1.0, 1.0])
    hidden = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [False, True, False],
            [False, True, False],
        ]
    )
    keys = torch.tensor([[10, 0, 3], [10, 0, 3], [11, 1, 4], [11, 1, 4]])
    advantages, active, metrics = grouped_masked_subproblem_advantages(
        rewards,
        hidden,
        keys,
        group_size=2,
    )
    assert advantages.tolist() == [-0.5, 0.5, 0.0, 0.0]
    assert active.tolist() == [True, False]
    assert metrics["mosc_active_group_fraction"].item() == pytest.approx(0.5)
    assert metrics["mosc_mixed_group_fraction"].item() == pytest.approx(0.5)
    assert metrics["mosc_all_correct_group_fraction"].item() == pytest.approx(0.5)

    bad_hidden = hidden.clone()
    bad_hidden[1] = torch.tensor([False, True, False])
    with pytest.raises(ValueError, match="share one hidden region"):
        grouped_masked_subproblem_advantages(
            rewards, bad_hidden, keys, group_size=2
        )

    bad_keys = keys.clone()
    bad_keys[1, 1] = 9
    with pytest.raises(ValueError, match="share one task/view/region key"):
        grouped_masked_subproblem_advantages(
            rewards, hidden, bad_keys, group_size=2
        )


def test_action_coefficients_exclude_revealed_and_padding_cells() -> None:
    advantages = torch.tensor([0.75, -0.25], requires_grad=True)
    hidden = torch.tensor([[True, False, True], [False, True, False]])
    coefficients = masked_subproblem_action_coefficients(advantages, hidden)
    assert coefficients.tolist() == [[0.75, 0.0, 0.75], [0.0, -0.25, 0.0]]
    assert not coefficients.requires_grad


def test_curriculum_reaches_all_regions_and_ends_at_zero_reveal() -> None:
    assert [curriculum_region_kind(step, 10) for step in range(1, 11)] == [
        "cell",
        "cell",
        "patch",
        "patch",
        "row",
        "row",
        "column",
        "column",
        "full",
        "full",
    ]
    assert curriculum_region_kind(1, 1) == "full"
    with pytest.raises(ValueError, match=r"\[1, total_steps\]"):
        curriculum_region_kind(0, 10)


def test_grouped_rollout_context_repeats_regions_and_never_hints_padding() -> None:
    labels = torch.tensor(
        [
            [2, 3, 1, -100],
            [4, 5, 6, 1],
        ]
    )
    context = build_grouped_rollout_context(
        labels,
        group_size=3,
        mask_token_id=12,
        grid_size=2,
        region_kind="cell",
        generator=torch.Generator().manual_seed(19),
    )
    assert context.fixed_output_hints.shape == (6, 4)
    for start in (0, 3):
        assert torch.equal(
            context.hidden_mask[start : start + 3],
            context.hidden_mask[start : start + 1].expand(3, -1),
        )
        assert torch.equal(
            context.fixed_output_hint_mask[start : start + 3],
            context.fixed_output_hint_mask[start : start + 1].expand(3, -1),
        )
    assert not context.fixed_output_hint_mask[0, 3]
    assert context.fixed_output_hint_mask[0, 2]  # partial stage exposes EOS
    assert not bool((context.fixed_output_hint_mask & context.hidden_mask).any())


def test_full_grouped_context_has_no_revealed_valid_actions() -> None:
    labels = torch.tensor([[2, 3, 1, -100]])
    context = build_grouped_rollout_context(
        labels,
        group_size=2,
        mask_token_id=12,
        grid_size=2,
        region_kind="full",
    )
    assert not bool(context.fixed_output_hint_mask.any())
    assert context.hidden_mask.tolist() == [
        [True, True, True, False],
        [True, True, True, False],
    ]


def test_mixed_context_pairs_answer_free_and_answer_guided_candidates() -> None:
    base = torch.tensor(
        [[False, True, True, False]] * 8,
        dtype=torch.bool,
    )
    mixed = mixed_answer_guided_hint_mask(base, group_size=4)
    expected_group = torch.tensor(
        [
            [False, False, False, False],
            [False, False, False, False],
            [False, True, True, False],
            [False, True, True, False],
        ]
    )
    assert torch.equal(mixed[:4], expected_group)
    assert torch.equal(mixed[4:], expected_group)


def test_mixed_context_fails_on_odd_or_misaligned_groups() -> None:
    base = torch.tensor([[False, True]] * 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="even group"):
        mixed_answer_guided_hint_mask(base, group_size=3)
    malformed = base.clone()
    malformed[1, 0] = True
    with pytest.raises(ValueError, match="share one base"):
        mixed_answer_guided_hint_mask(malformed, group_size=4)
