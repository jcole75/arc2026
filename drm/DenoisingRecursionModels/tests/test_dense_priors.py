from __future__ import annotations

from dataclasses import replace

from models.dense_priors import (
    DenseInputShapeLogitPrior,
    DenseLocalContrastResidual,
    RoleSeparatedDenseFusion,
    SupportEditLogitPrior,
)
from models.loop_residual_memory import LoopResidualContext, loop_clock
import pytest
import torch


HIDDEN_SIZE = 8
VOCAB_SIZE = 13
MASK_TOKEN_ID = 12


def _shape_prior(*, mode: str = "full") -> DenseInputShapeLogitPrior:
    return DenseInputShapeLogitPrior(
        hidden_size=HIDDEN_SIZE,
        vocab_size=VOCAB_SIZE,
        mask_token_id=MASK_TOKEN_ID,
        mode=mode,
    )


@pytest.mark.parametrize("mode", ("full", "eos_only", "interior_only"))
def test_dense_input_shape_prior_is_exact_identity_at_zero_start(
    mode: str,
) -> None:
    module = _shape_prior(mode=mode)
    hidden_states = torch.randn(2, 6, HIDDEN_SIZE)
    query_inputs = torch.tensor(
        [
            [0, 1, 2, 7, 0, MASK_TOKEN_ID],
            [2, 3, 1, 0, 11, MASK_TOKEN_ID],
        ],
    )
    logits = torch.randn(2, 6, VOCAB_SIZE)

    output = module(logits, hidden_states, query_inputs)
    delta, diagnostics = module.logit_delta(
        hidden_states,
        query_inputs,
    )

    assert torch.equal(output, logits)
    assert torch.count_nonzero(delta) == 0
    assert diagnostics["gate_abs"].item() == 0
    assert diagnostics["prior_rms"].item() == 0


def test_dense_input_shape_prior_preserves_category_not_color() -> None:
    module = _shape_prior()
    with torch.no_grad():
        module.gate_bias.fill_(1)
    hidden_states = torch.zeros(1, 5, HIDDEN_SIZE)
    query_inputs = torch.tensor([[0, 1, 2, 8, MASK_TOKEN_ID]])

    delta, _ = module.logit_delta(hidden_states, query_inputs)

    assert delta[0, 0, 0] == delta[0, 0].max()
    assert delta[0, 1, 1] == delta[0, 1].max()
    for token_index in (2, 3):
        color_scores = delta[
            0,
            token_index,
            2:12,
        ]
        torch.testing.assert_close(
            color_scores,
            color_scores[0].expand_as(color_scores),
        )
        assert color_scores[0] == delta[0, token_index].max()
    assert torch.count_nonzero(delta[0, 4]) == 0


def test_dense_input_shape_controls_isolate_eos_and_interior() -> None:
    eos_only = _shape_prior(mode="eos_only")
    interior_only = _shape_prior(mode="interior_only")
    with torch.no_grad():
        eos_only.gate_bias.fill_(1)
        interior_only.gate_bias.fill_(1)
    hidden_states = torch.zeros(1, 3, HIDDEN_SIZE)
    query_inputs = torch.tensor([[0, 1, 2]])

    eos_delta, _ = eos_only.logit_delta(hidden_states, query_inputs)
    interior_delta, _ = interior_only.logit_delta(
        hidden_states,
        query_inputs,
    )

    assert torch.count_nonzero(eos_delta[0, 0]) == 0
    assert torch.count_nonzero(eos_delta[0, 1]) > 0
    assert torch.count_nonzero(eos_delta[0, 2]) == 0
    assert torch.count_nonzero(interior_delta[0, :2]) == 0
    assert torch.count_nonzero(interior_delta[0, 2]) > 0


def test_dense_input_shape_gate_receives_gradient_at_zero_start() -> None:
    module = _shape_prior()
    hidden_states = torch.randn(2, 5, HIDDEN_SIZE)
    query_inputs = torch.tensor(
        [[0, 1, 2, 3, 4], [1, 0, 5, 6, 7]]
    )
    delta, _ = module.logit_delta(hidden_states, query_inputs)
    weights = torch.linspace(0.5, 1.5, delta.numel()).reshape_as(delta)

    (delta * weights).sum().backward()

    assert module.gate_weight.grad is not None
    assert module.gate_bias.grad is not None
    assert module.gate_weight.grad.abs().sum().item() > 0
    assert module.gate_bias.grad.abs().item() > 0


def _local_contrast(
    *,
    mode: str = "grid",
    grid_tokens: int = 9,
    prefix_tokens: int = 1,
) -> DenseLocalContrastResidual:
    return DenseLocalContrastResidual(
        hidden_size=HIDDEN_SIZE,
        grid_tokens=grid_tokens,
        prefix_tokens=prefix_tokens,
        mode=mode,
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"hidden_size": 0}, "hidden_size"),
        ({"grid_tokens": 8}, "square"),
        ({"prefix_tokens": -1}, "nonnegative"),
        ({"mode": "invalid"}, "mode must"),
    ),
)
def test_dense_local_contrast_validates_configuration(
    updates: dict,
    match: str,
) -> None:
    kwargs = {
        "hidden_size": HIDDEN_SIZE,
        "grid_tokens": 9,
        "prefix_tokens": 1,
        "mode": "grid",
    }
    kwargs.update(updates)
    with pytest.raises(ValueError, match=match):
        DenseLocalContrastResidual(**kwargs)


@pytest.mark.parametrize("mode", ("grid", "permuted_grid", "flat_1d"))
def test_dense_local_contrast_is_exact_identity_at_initialization(
    mode: str,
) -> None:
    module = _local_contrast(mode=mode)
    hidden_states = torch.randn(2, 10, HIDDEN_SIZE)

    output, diagnostics = module(hidden_states)

    assert torch.equal(output, hidden_states)
    assert diagnostics["gate_abs"].item() == 0
    assert diagnostics["residual_rms"].item() == 0
    assert diagnostics["contrast_rms"].item() > 0


def test_dense_local_contrast_preserves_prefix_and_constant_grid() -> None:
    module = _local_contrast()
    with torch.no_grad():
        module.gate_bias.fill_(1)
    prefix = torch.randn(2, 1, HIDDEN_SIZE)
    cell = torch.randn(2, 1, HIDDEN_SIZE)
    hidden_states = torch.cat((prefix, cell.expand(-1, 9, -1)), dim=1)

    output, diagnostics = module(hidden_states)

    assert torch.equal(output[:, :1], prefix)
    torch.testing.assert_close(
        output[:, 1:],
        hidden_states[:, 1:],
        rtol=0,
        atol=1e-6,
    )
    assert diagnostics["gate_abs"].item() > 0
    assert diagnostics["residual_rms"].item() < 1e-6


def test_dense_local_contrast_uses_true_grid_adjacency() -> None:
    grid = _local_contrast(mode="grid")
    permuted = _local_contrast(mode="permuted_grid")
    permuted.load_state_dict(grid.state_dict(), strict=True)
    with torch.no_grad():
        grid.gate_bias.fill_(0.75)
        permuted.gate_bias.fill_(0.75)
    generator = torch.Generator().manual_seed(337)
    hidden_states = torch.randn(
        2,
        10,
        HIDDEN_SIZE,
        generator=generator,
    )

    grid_output, _ = grid(hidden_states)
    permuted_output, _ = permuted(hidden_states)

    assert not torch.equal(grid_output, permuted_output)
    assert torch.equal(grid_output[:, :1], hidden_states[:, :1])
    assert torch.equal(permuted_output[:, :1], hidden_states[:, :1])


def test_dense_local_contrast_gate_receives_gradient_at_zero_start() -> None:
    module = _local_contrast()
    hidden_states = torch.randn(2, 10, HIDDEN_SIZE, requires_grad=True)
    output, _ = module(hidden_states)
    weights = torch.linspace(0.5, 1.5, output.numel()).reshape_as(output)

    (output * weights).sum().backward()

    assert module.gate_weight.grad is not None
    assert module.gate_bias.grad is not None
    assert module.gate_weight.grad.abs().sum().item() > 0
    assert module.gate_bias.grad.abs().item() > 0


def _edit_prior(
    *,
    mode: str = "support_with_copy_fallback",
) -> SupportEditLogitPrior:
    torch.manual_seed(7)
    return SupportEditLogitPrior(
        hidden_size=HIDDEN_SIZE,
        vocab_size=VOCAB_SIZE,
        mask_token_id=MASK_TOKEN_ID,
        mode=mode,
    )


def _supports() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Batch row 0 observes color 0 -> color 3 twice and color 1 -> color 2.
    # Its second support is masked and must not add contradictory edits.
    # Batch row 1 has no valid supports, so every source row must copy.
    support_inputs = torch.tensor(
        [
            [
                [2, 2, 3, 0, 1, MASK_TOKEN_ID],
                [2, 3, 4, 5, 6, 7],
            ],
            [
                [2, 3, 4, 5, 6, 7],
                [7, 8, 9, 10, 11, 2],
            ],
        ],
    )
    support_labels = torch.tensor(
        [
            [
                [5, 5, 4, 0, 1, MASK_TOKEN_ID],
                [11, 11, 11, 11, 11, 11],
            ],
            [
                [3, 4, 5, 6, 7, 8],
                [8, 9, 10, 11, 2, 3],
            ],
        ],
    )
    support_mask = torch.tensor(
        [[True, False], [False, False]],
    )
    return support_inputs, support_labels, support_mask


def _loop_context(batch_size: int) -> LoopResidualContext:
    return LoopResidualContext(
        task_vector=torch.randn(batch_size, HIDDEN_SIZE),
        outer_timestep=torch.linspace(0.2, 0.8, batch_size),
        mask_fraction=torch.linspace(0.9, 0.1, batch_size),
        inner_step=1,
        inner_steps=2,
        mode=0,
        loop_call=2,
        total_loop_calls=5,
    )


def _fusion_inputs(
    *,
    batch_size: int = 2,
    token_count: int = 5,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(29)
    return (
        torch.randn(
            batch_size,
            token_count,
            HIDDEN_SIZE,
            generator=generator,
        ),
        torch.randn(
            batch_size,
            token_count,
            HIDDEN_SIZE,
            generator=generator,
        ),
        torch.randn(
            batch_size,
            token_count,
            HIDDEN_SIZE,
            generator=generator,
        ),
        torch.randn(batch_size, HIDDEN_SIZE, generator=generator),
    )


def test_support_edit_prior_builds_aligned_transition_distributions() -> None:
    module = _edit_prior()
    support_inputs, support_labels, support_mask = _supports()

    distributions, seen = module.build_transition_distributions(
        support_inputs,
        support_labels,
        support_mask,
    )

    assert distributions.shape == (2, 10, 10)
    torch.testing.assert_close(
        distributions.sum(dim=-1),
        torch.ones(2, 10),
    )
    assert seen[0, :2].tolist() == [True, True]
    assert not seen[0, 2:].any()
    assert not seen[1].any()
    # Vocabulary ids 2 -> 5 represent ARC colors 0 -> 3.
    assert distributions[0, 0, 3].item() == 1
    assert distributions[0, 1, 2].item() == 1
    # Unseen source color 2 and every row without supports copy themselves.
    assert distributions[0, 2, 2].item() == 1
    torch.testing.assert_close(distributions[1], torch.eye(10))


def test_support_edit_prior_is_exact_identity_at_initialization() -> None:
    module = _edit_prior()
    support_inputs, support_labels, support_mask = _supports()
    logits = torch.randn(2, 6, VOCAB_SIZE)
    hidden_states = torch.randn(2, 6, HIDDEN_SIZE)
    query_inputs = torch.tensor(
        [
            [2, 3, 4, 0, 1, MASK_TOKEN_ID],
            [2, 3, 4, 5, 6, 7],
        ],
    )

    output = module(
        logits,
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )
    delta, diagnostics = module.logit_delta(
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )

    assert torch.equal(output, logits)
    assert torch.count_nonzero(delta) == 0
    assert diagnostics["gate_abs"].item() == 0
    assert diagnostics["prior_rms"].item() == 0
    assert diagnostics["seen_row_fraction"].item() == pytest.approx(0.1)
    assert diagnostics[
        "query_seen_transition_fraction"
    ].item() == pytest.approx(2 / 9)
    assert diagnostics[
        "query_copy_fallback_fraction"
    ].item() == pytest.approx(7 / 9)


def test_support_edit_prior_favors_edits_and_copy_fallback_per_cell() -> None:
    module = _edit_prior()
    with torch.no_grad():
        module.gate_bias.fill_(1)
    support_inputs, support_labels, support_mask = _supports()
    hidden_states = torch.zeros(2, 4, HIDDEN_SIZE)
    query_inputs = torch.tensor(
        [
            [2, 3, 4, 0],
            [2, 4, 1, MASK_TOKEN_ID],
        ],
    )
    logits = torch.zeros(2, 4, VOCAB_SIZE)

    output = module(
        logits,
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )

    # Seen edit rows favor their support-derived target color.
    assert output[0, 0, 5] == output[0, 0, 2:].max()
    assert output[0, 1, 4] == output[0, 1, 2:].max()
    # An unseen source row, and all rows in the no-support example, copy.
    assert output[0, 2, 4] == output[0, 2, 2:].max()
    assert output[1, 0, 2] == output[1, 0, 2:].max()
    assert output[1, 1, 4] == output[1, 1, 2:].max()
    # PAD/EOS/MASK query cells and every non-color vocabulary logit are ignored.
    assert torch.count_nonzero(output[0, 3]) == 0
    assert torch.count_nonzero(output[1, 2:]) == 0
    assert torch.count_nonzero(output[..., :2]) == 0
    assert torch.count_nonzero(output[..., MASK_TOKEN_ID]) == 0


def test_support_edit_prior_observed_only_makes_unseen_rows_neutral() -> None:
    module = _edit_prior(mode="observed_only_neutral")
    with torch.no_grad():
        module.gate_bias.fill_(1)
    support_inputs, support_labels, support_mask = _supports()
    hidden_states = torch.zeros(2, 4, HIDDEN_SIZE)
    query_inputs = torch.tensor(
        [
            [2, 3, 4, 0],
            [2, 4, 1, MASK_TOKEN_ID],
        ],
    )

    delta, diagnostics = module.logit_delta(
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )

    # Seen source rows keep the empirical edits.
    assert delta[0, 0, 5] == delta[0, 0, 2:].max()
    assert delta[0, 1, 4] == delta[0, 1, 2:].max()
    assert delta[0, :2].abs().sum() > 0
    # Every unseen source row is uniform before centering, hence exactly
    # neutral rather than an implicit copy prior.
    assert torch.count_nonzero(delta[0, 2:]) == 0
    assert torch.count_nonzero(delta[1]) == 0
    assert diagnostics[
        "query_seen_transition_fraction"
    ].item() == pytest.approx(2 / 5)
    assert diagnostics["query_copy_fallback_fraction"].item() == 0


def test_support_edit_prior_identity_control_ignores_support_edits() -> None:
    identity = _edit_prior(mode="identity_copy_only")
    default = _edit_prior()
    identity.load_state_dict(default.state_dict(), strict=True)
    with torch.no_grad():
        identity.gate_bias.fill_(1)
        default.gate_bias.fill_(1)
    support_inputs, support_labels, support_mask = _supports()
    hidden_states = torch.zeros(2, 3, HIDDEN_SIZE)
    query_inputs = torch.tensor([[2, 3, 4], [2, 3, 4]])

    identity_delta, diagnostics = identity.logit_delta(
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )
    default_delta, _ = default.logit_delta(
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )

    for batch_index in range(2):
        for token_index, source_token in enumerate(
            query_inputs[batch_index]
        ):
            color_logits = identity_delta[batch_index, token_index, 2:12]
            assert (
                color_logits.argmax().item()
                == source_token.item() - 2
            )
    # In particular, support-observed 0->3 and 1->2 edits do not survive.
    assert identity_delta[0, 0, 2] > identity_delta[0, 0, 5]
    assert identity_delta[0, 1, 3] > identity_delta[0, 1, 4]
    assert default_delta[0, 0, 5] > default_delta[0, 0, 2]
    assert default_delta[0, 1, 4] > default_delta[0, 1, 3]
    # This mode applies an identity prior by design; it never invokes the
    # default arm's unseen-row fallback.
    assert diagnostics["query_copy_fallback_fraction"].item() == 0
    assert identity.state_dict().keys() == default.state_dict().keys()
    assert sum(p.numel() for p in identity.parameters()) == sum(
        p.numel() for p in default.parameters()
    )


def test_support_edit_prior_rejects_unknown_control_mode() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        _edit_prior(mode="unknown")


def test_support_edit_prior_empty_query_has_finite_zero_diagnostics() -> None:
    module = _edit_prior()
    support_inputs, support_labels, support_mask = _supports()
    query_inputs = torch.tensor(
        [
            [0, 1, MASK_TOKEN_ID],
            [MASK_TOKEN_ID, 0, 1],
        ]
    )

    delta, diagnostics = module.logit_delta(
        torch.randn(2, 3, HIDDEN_SIZE),
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )

    assert torch.count_nonzero(delta) == 0
    for name in (
        "query_seen_transition_fraction",
        "query_copy_fallback_fraction",
    ):
        assert torch.isfinite(diagnostics[name])
        assert diagnostics[name].item() == 0


def test_support_edit_prior_zero_start_gate_receives_gradient() -> None:
    module = _edit_prior()
    support_inputs, support_labels, support_mask = _supports()
    hidden_states = torch.randn(2, 3, HIDDEN_SIZE)
    query_inputs = torch.tensor([[2, 3, 4], [2, 3, 4]])
    logits = torch.zeros(2, 3, VOCAB_SIZE)

    output = module(
        logits,
        hidden_states,
        query_inputs,
        support_inputs,
        support_labels,
        support_mask,
    )
    loss = -output[0, 0, 5] - output[1, 1, 3]
    loss.backward()

    assert module.gate_weight.grad is not None
    assert module.gate_weight.grad.abs().sum() > 0
    assert module.gate_bias.grad is not None
    assert module.gate_bias.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ("role_separated", "summed_state"))
def test_role_fusion_is_exact_zero_at_initialization(mode: str) -> None:
    torch.manual_seed(13)
    module = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
        mode=mode,
    )
    hidden, injection, immutable, task = _fusion_inputs()
    context = _loop_context(hidden.shape[0])

    output = module(hidden, injection, immutable, task, context)

    assert output.shape == hidden.shape
    assert torch.count_nonzero(output) == 0


def test_role_fusion_accepts_context_or_explicit_clock() -> None:
    module = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
    )
    with torch.no_grad():
        module.fusion_up.weight.normal_()
    hidden, injection, immutable, task = _fusion_inputs()
    context = _loop_context(hidden.shape[0])
    explicit_clock = loop_clock(context, dtype=hidden.dtype)

    from_context = module(hidden, injection, immutable, task, context)
    from_clock = module(
        hidden,
        injection,
        immutable,
        task,
        explicit_clock,
    )

    torch.testing.assert_close(from_context, from_clock)


def test_role_separation_distinguishes_roles_but_summed_control_does_not() -> None:
    torch.manual_seed(37)
    separated = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
        mode="role_separated",
    )
    summed = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
        mode="summed_state",
    )
    summed.load_state_dict(separated.state_dict())
    with torch.no_grad():
        separated.fusion_up.weight.normal_()
    summed.load_state_dict(separated.state_dict())
    hidden, injection, immutable, task = _fusion_inputs()
    clock = torch.randn(hidden.shape[0], 9)

    separated_original = separated(
        hidden,
        injection,
        immutable,
        task,
        clock,
    )
    separated_swapped = separated(
        injection,
        hidden,
        immutable,
        task,
        clock,
    )
    summed_original = summed(
        hidden,
        injection,
        immutable,
        task,
        clock,
    )
    summed_swapped = summed(
        injection,
        hidden,
        immutable,
        task,
        clock,
    )

    assert not torch.allclose(separated_original, separated_swapped)
    torch.testing.assert_close(summed_original, summed_swapped)
    assert sum(p.numel() for p in separated.parameters()) == sum(
        p.numel() for p in summed.parameters()
    )


def test_role_fusion_control_uses_the_same_projection_shape() -> None:
    separated = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
        mode="role_separated",
    )
    summed = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
        mode="summed_state",
    )
    hidden, injection, immutable, task = _fusion_inputs()
    clock = torch.randn(hidden.shape[0], 9)
    projection_shapes: dict[str, torch.Size] = {}

    def record_shape(name: str):
        def hook(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
        ) -> None:
            projection_shapes[name] = args[0].shape

        return hook

    separated.role_projection.register_forward_pre_hook(
        record_shape("separated")
    )
    summed.role_projection.register_forward_pre_hook(record_shape("summed"))

    separated(hidden, injection, immutable, task, clock)
    summed(hidden, injection, immutable, task, clock)

    expected = torch.Size(
        (
            hidden.shape[0],
            hidden.shape[1],
            4,
            HIDDEN_SIZE,
        )
    )
    assert projection_shapes == {
        "separated": expected,
        "summed": expected,
    }


def test_role_fusion_zero_start_trains_output_projection_first() -> None:
    module = RoleSeparatedDenseFusion(
        hidden_size=HIDDEN_SIZE,
        rank=4,
    )
    hidden, injection, immutable, task = _fusion_inputs()
    hidden.requires_grad_()
    context = replace(_loop_context(hidden.shape[0]), task_vector=task)

    output = module(hidden, injection, immutable, task, context)
    output.square().sum().backward()

    # A squared zero residual has no learning signal; use an upstream linear
    # objective to check the intended zero-start gradient path.
    module.zero_grad(set_to_none=True)
    output = module(hidden, injection, immutable, task, context)
    output.sum().backward()

    assert module.fusion_up.weight.grad is not None
    assert module.fusion_up.weight.grad.abs().sum() > 0
    assert hidden.grad is not None
    assert torch.count_nonzero(hidden.grad) == 0
