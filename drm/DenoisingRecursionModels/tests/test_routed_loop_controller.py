from __future__ import annotations

from dataclasses import replace

from drm_optimizers import split_muon_parameters
from models.routed_loop_controller import (
    RoutedLoopController,
    RoutedLoopControllerContext,
)
import pytest
import torch


GRID_TOKENS = 30 * 30
PREFIX_TOKENS = 2
HIDDEN_SIZE = 8
NUM_OPTIONS = 4


def _controller(
    mode: str,
    *,
    microsteps: int = 2,
    option_dwell: int = 2,
    budget_target: float = 0.5,
    clock_film: bool = False,
) -> RoutedLoopController:
    torch.manual_seed(17)
    return RoutedLoopController(
        hidden_size=HIDDEN_SIZE,
        grid_tokens=GRID_TOKENS,
        prefix_tokens=PREFIX_TOKENS,
        mode=mode,
        num_options=NUM_OPTIONS,
        rank=4,
        microsteps=microsteps,
        option_dwell=option_dwell,
        budget_target=budget_target,
        clock_film=clock_film,
    )


def _inputs(
    batch_size: int = 4,
) -> tuple[torch.Tensor, RoutedLoopControllerContext]:
    generator = torch.Generator().manual_seed(123)
    hidden_states = torch.randn(
        batch_size,
        PREFIX_TOKENS + GRID_TOKENS,
        HIDDEN_SIZE,
        generator=generator,
    )
    task_vector = torch.randn(
        batch_size,
        HIDDEN_SIZE,
        generator=generator,
    )
    context = RoutedLoopControllerContext(
        task_vector=task_vector,
        outer_timestep=torch.linspace(0.1, 0.9, batch_size),
        mask_fraction=torch.linspace(0.8, 0.2, batch_size),
        inner_step=1,
        inner_steps=3,
        mode=0,
        route_call=2,
        total_route_calls=8,
    )
    return hidden_states, context


@pytest.mark.parametrize(
    "mode",
    ("option_critic", "adaptive_depth", "branching"),
)
def test_controller_is_exact_identity_at_initialization(mode: str) -> None:
    controller = _controller(mode)
    controller.train()
    hidden_states, context = _inputs()

    output, diagnostics = controller(hidden_states, context=context)

    assert output.shape == hidden_states.shape
    assert torch.equal(output, hidden_states)
    assert torch.equal(output[:, :PREFIX_TOKENS], hidden_states[:, :PREFIX_TOKENS])
    assert diagnostics["aux_loss"].requires_grad
    assert diagnostics["route_probabilities"].shape == (
        hidden_states.shape[0],
        controller.microsteps,
        NUM_OPTIONS,
    )
    torch.testing.assert_close(
        diagnostics["route_probabilities"].sum(dim=-1),
        torch.ones(hidden_states.shape[0], controller.microsteps),
    )
    assert diagnostics["route_loads"].shape == (NUM_OPTIONS,)
    torch.testing.assert_close(
        diagnostics["route_loads"].sum(),
        torch.tensor(1.0),
    )
    assert diagnostics["route_indices"].shape == (
        hidden_states.shape[0],
        controller.microsteps,
    )
    assert diagnostics["depths"].shape == (hidden_states.shape[0],)
    assert diagnostics["termination"].shape == (
        hidden_states.shape[0],
        controller.microsteps,
    )
    assert diagnostics["policy_term"].shape == (
        hidden_states.shape[0],
        controller.microsteps,
    )
    assert diagnostics["value_term"].shape == (
        hidden_states.shape[0],
        controller.microsteps,
    )
    assert diagnostics["value"].shape == (hidden_states.shape[0],)


def test_clock_film_is_exact_identity_and_receives_gradient() -> None:
    controller = _controller(
        "option_critic",
        microsteps=1,
        clock_film=True,
    )
    controller.train()
    hidden_states, context = _inputs()

    output, _ = controller(hidden_states, context=context)
    assert torch.equal(output, hidden_states)
    output[:, PREFIX_TOKENS:].sum().backward()

    gradient = controller.clock_film[-1].weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_clock_film_changes_modulation_with_loop_clock() -> None:
    controller = _controller(
        "option_critic",
        microsteps=1,
        clock_film=True,
    )
    controller.eval()
    hidden_states, context = _inputs(batch_size=2)
    hidden_states = hidden_states[:1].expand(2, -1, -1).clone()
    context = replace(
        context,
        task_vector=context.task_vector[:1].expand(2, -1).clone(),
        outer_timestep=torch.tensor((0.1, 0.9)),
        mask_fraction=torch.full((2,), 0.5),
    )
    with torch.no_grad():
        controller.clock_film[-1].weight.fill_(0.01)

    output, _ = controller(hidden_states, context=context)
    first_delta = output[0] - hidden_states[0]
    second_delta = output[1] - hidden_states[1]

    assert torch.count_nonzero(first_delta) > 0
    assert not torch.equal(first_delta, second_delta)


@pytest.mark.parametrize(
    "mode",
    ("option_critic", "adaptive_depth", "branching"),
)
def test_forced_route_is_respected_and_exposes_distinct_operators(
    mode: str,
) -> None:
    controller = _controller(mode, microsteps=1)
    controller.eval()
    hidden_states, context = _inputs(batch_size=2)

    identity_outputs = []
    for route_index in range(NUM_OPTIONS):
        output, diagnostics = controller(
            hidden_states,
            context=context,
            forced_route=route_index,
        )
        identity_outputs.append(output)
        assert torch.equal(output, hidden_states)
        assert torch.all(diagnostics["route_indices"] == route_index)
    assert all(torch.equal(identity_outputs[0], item) for item in identity_outputs[1:])

    with torch.no_grad():
        for route_index, operator in enumerate(
            controller.operator_bank.operators
        ):
            operator.up.weight.fill_(0.01 * (route_index + 1))

    routed_outputs = [
        controller(
            hidden_states,
            context=context,
            forced_route=route_index,
        )[0]
        for route_index in range(NUM_OPTIONS)
    ]
    for left in range(NUM_OPTIONS):
        for right in range(left + 1, NUM_OPTIONS):
            assert not torch.equal(routed_outputs[left], routed_outputs[right])

    with pytest.raises(ValueError, match="outside option bank"):
        controller(hidden_states, context=context, forced_route=NUM_OPTIONS)


@pytest.mark.parametrize(
    "mode",
    ("option_critic", "adaptive_depth", "branching"),
)
def test_controller_objectives_backpropagate_to_operators_policy_and_value(
    mode: str,
) -> None:
    controller = _controller(mode)
    controller.train()
    hidden_states, context = _inputs(batch_size=4)

    output, diagnostics = controller(hidden_states, context=context)
    operator_objective = output[:, PREFIX_TOKENS:].sum()
    policy_objective = -diagnostics["policy_log_prob"].mean()
    value_objective = (diagnostics["value"] - 1.0).square().mean()
    loss = (
        operator_objective
        + diagnostics["aux_loss"]
        + policy_objective
        + value_objective
    )
    loss.backward()

    for operator in controller.operator_bank.operators:
        assert operator.up.weight.grad is not None
        assert torch.count_nonzero(operator.up.weight.grad) > 0
    assert controller.policy[-1].weight.grad is not None
    assert torch.count_nonzero(controller.policy[-1].weight.grad) > 0

    assert controller.value[-1].weight.grad is not None
    assert torch.count_nonzero(controller.value[-1].weight.grad) > 0
    if mode == "branching":
        assert controller.branch_compare[-1].weight.grad is not None
        assert torch.count_nonzero(
            controller.branch_compare[-1].weight.grad
        ) > 0

    if mode == "adaptive_depth":
        assert controller.depth_policy[-1].weight.grad is not None
        assert torch.count_nonzero(controller.depth_policy[-1].weight.grad) > 0


def test_branching_value_baseline_is_independent_of_current_action() -> None:
    controller = _controller("branching", microsteps=1)
    controller.eval()
    hidden_states, context = _inputs(batch_size=3)
    with torch.no_grad():
        for option_index, operator in enumerate(
            controller.operator_bank.operators
        ):
            operator.up.weight.fill_(0.02 * (option_index + 1))
        controller.value[-1].weight.fill_(0.03)
        controller.branch_compare[-1].weight.fill_(0.05)

    _, route_zero = controller(
        hidden_states,
        context=context,
        forced_route=0,
    )
    _, route_one = controller(
        hidden_states,
        context=context,
        forced_route=1,
    )

    torch.testing.assert_close(
        route_zero["value_term"],
        route_one["value_term"],
    )
    assert torch.count_nonzero(route_zero["value_term"]) > 0


def test_sampled_branching_retains_only_committed_operator_graph() -> None:
    controller = _controller("branching", microsteps=1)
    controller.train()
    hidden_states, context = _inputs(batch_size=1)
    context = replace(
        context,
        policy_uniforms=torch.zeros(1, 1, 2),
    )

    output, diagnostics = controller(hidden_states, context=context)
    assert diagnostics["route_indices"].item() == 0
    output[:, PREFIX_TOKENS:].sum().backward()

    gradients = [
        operator.up.weight.grad
        for operator in controller.operator_bank.operators
    ]
    assert gradients[0] is not None
    assert torch.count_nonzero(gradients[0]) > 0
    assert all(gradient is None for gradient in gradients[1:])


def test_sampled_adaptive_budget_has_depth_policy_gradient() -> None:
    controller = _controller(
        "adaptive_depth",
        microsteps=3,
        budget_target=0.5,
    )
    controller.train()
    hidden_states, context = _inputs(batch_size=4)
    context = replace(
        context,
        policy_uniforms=torch.rand(
            4,
            3,
            2,
            generator=torch.Generator().manual_seed(314),
        ),
    )

    _, diagnostics = controller(hidden_states, context=context)
    assert diagnostics["budget_term"].requires_grad
    diagnostics["budget_term"].backward()

    gradient = controller.depth_policy[-1].weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_adaptive_reopen_ignores_routes_proposed_while_inactive() -> None:
    class RecordingPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features: list[torch.Tensor] = []

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            self.features.append(features.detach().clone())
            return features.new_zeros(features.shape[0], NUM_OPTIONS)

    class ScriptedDepthPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0
            self.actions = (0, 1, 0, 2)

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            action = self.actions[self.index]
            self.index += 1
            logits = features.new_full((features.shape[0], 3), -20)
            logits[:, action] = 20
            return logits

    controller = _controller("adaptive_depth", microsteps=4)
    recorder = RecordingPolicy()
    controller.policy = recorder
    controller.depth_policy = ScriptedDepthPolicy()
    controller.train()
    with torch.no_grad():
        for option_index in range(NUM_OPTIONS):
            controller.option_embeddings[option_index].fill_(
                option_index + 1
            )
    hidden_states, context = _inputs(batch_size=1)
    context = replace(
        context,
        policy_uniforms=torch.tensor(
            [[[0.10, 0.5], [0.30, 0.5], [0.60, 0.5], [0.90, 0.5]]]
        ),
    )

    controller(hidden_states, context=context)

    # Microstep zero executes option 0. HALT and the following inactive
    # CONTINUE must not overwrite that option with their unused proposals, so
    # REOPEN at microstep three still sees option 0's embedding.
    previous_option = recorder.features[3][
        :, 2 * HIDDEN_SIZE : 3 * HIDDEN_SIZE
    ]
    torch.testing.assert_close(
        previous_option,
        controller.option_embeddings[0].unsqueeze(0),
    )


def test_adaptive_depth_reports_continue_and_halt_trajectories() -> None:
    controller = _controller("adaptive_depth", microsteps=3)
    controller.eval()
    hidden_states, context = _inputs(batch_size=2)

    output, diagnostics = controller(hidden_states, context=context)

    assert torch.equal(output, hidden_states)
    torch.testing.assert_close(
        diagnostics["depths"],
        torch.full((2,), 3.0),
    )
    torch.testing.assert_close(diagnostics["continue_rate"], torch.tensor(1.0))
    torch.testing.assert_close(diagnostics["halt_rate"], torch.tensor(0.0))
    assert torch.all(diagnostics["termination"] > 0)
    assert torch.all(diagnostics["termination"] < 1)

    with torch.no_grad():
        controller.depth_policy[-1].bias.copy_(torch.tensor((-2.0, 2.0, -2.0)))
    halted_output, halted = controller(hidden_states, context=context)

    assert torch.equal(halted_output, hidden_states)
    torch.testing.assert_close(halted["depths"], torch.zeros(2))
    torch.testing.assert_close(halted["continue_rate"], torch.tensor(0.0))
    torch.testing.assert_close(halted["halt_rate"], torch.tensor(1.0))
    assert halted["mean_depth"].item() == 0.0


def test_sparse_dispatch_and_argmax_load_expose_training_eval_gap() -> None:
    controller = _controller("option_critic", microsteps=1)
    hidden_states, context = _inputs(batch_size=8)
    dispatched_batch_sizes = [[] for _ in range(NUM_OPTIONS)]
    handles = [
        operator.register_forward_hook(
            lambda _module, arguments, _output, option_index=option_index: (
                dispatched_batch_sizes[option_index].append(
                    arguments[0].shape[0]
                )
            )
        )
        for option_index, operator in enumerate(
            controller.operator_bank.operators
        )
    ]
    try:
        controller.train()
        _, training = controller(hidden_states, context=context)
        assert dispatched_batch_sizes == [[2], [2], [2], [2]]
        torch.testing.assert_close(
            training["route_loads"],
            torch.full((NUM_OPTIONS,), 0.25),
        )
        torch.testing.assert_close(
            training["argmax_load"],
            torch.tensor((1.0, 0.0, 0.0, 0.0)),
        )

        for calls in dispatched_batch_sizes:
            calls.clear()
        controller.eval()
        _, evaluation = controller(hidden_states, context=context)
        assert dispatched_batch_sizes == [[8], [], [], []]
        torch.testing.assert_close(
            evaluation["argmax_load"],
            torch.tensor((1.0, 0.0, 0.0, 0.0)),
        )
    finally:
        for handle in handles:
            handle.remove()


def test_stateless_uniforms_sample_routes_without_consuming_rng() -> None:
    controller = _controller("branching", microsteps=1)
    controller.train()
    hidden_states, context = _inputs(batch_size=4)
    sampled_context = replace(
        context,
        policy_uniforms=torch.tensor(
            (
                ((0.01, 0.1),),
                ((0.26, 0.2),),
                ((0.51, 0.3),),
                ((0.76, 0.4),),
            )
        ),
    )

    before = torch.random.get_rng_state().clone()
    _, diagnostics = controller(
        hidden_states,
        context=sampled_context,
    )
    after = torch.random.get_rng_state().clone()

    assert torch.equal(before, after)
    torch.testing.assert_close(
        diagnostics["route_indices"].squeeze(1),
        torch.arange(NUM_OPTIONS),
    )
    assert diagnostics["policy_log_prob"].requires_grad


def test_sampled_option_trajectory_masks_forced_dwell_log_probs() -> None:
    controller = _controller(
        "option_critic",
        microsteps=3,
        option_dwell=2,
    )
    controller.train()
    hidden_states, context = _inputs(batch_size=1)
    sampled_context = replace(
        context,
        policy_uniforms=torch.tensor(
            (((0.10, 0.10), (0.30, 0.20), (0.60, 0.99)),)
        ),
    )

    _, diagnostics = controller(
        hidden_states,
        context=sampled_context,
    )
    option_log_probability = torch.log(torch.tensor(0.25))
    terminate_log_probability = torch.log_softmax(
        torch.tensor((2.0, -2.0)),
        dim=0,
    )[1]
    expected = (
        2 * option_log_probability + terminate_log_probability
    )

    torch.testing.assert_close(
        diagnostics["policy_log_prob"].squeeze(0),
        expected,
    )
    assert diagnostics["route_indices"].tolist() == [[0, 0, 2]]
    # The middle proposal is blocked by dwell, but option 0 really does
    # execute there.  Utilization therefore counts the sticky execution while
    # the actor correctly omits the unused proposal's log probability.
    torch.testing.assert_close(
        diagnostics["route_loads"],
        torch.tensor((2 / 3, 0.0, 1 / 3, 0.0)),
    )
    torch.testing.assert_close(
        diagnostics["route_execution_mask"],
        torch.ones(1, 3),
    )
    torch.testing.assert_close(
        diagnostics["route_regularizer_mask"],
        torch.ones(1, 3),
    )


def test_sampled_adaptive_halt_credits_depth_but_not_unused_route() -> None:
    controller = _controller("adaptive_depth", microsteps=1)
    controller.train()
    hidden_states, context = _inputs(batch_size=1)
    sampled_context = replace(
        context,
        policy_uniforms=torch.tensor((((0.76, 0.98),),)),
    )

    _, diagnostics = controller(
        hidden_states,
        context=sampled_context,
    )
    expected = torch.log_softmax(
        torch.tensor((2.0, -2.0, -2.0)),
        dim=0,
    )[1]

    torch.testing.assert_close(
        diagnostics["policy_log_prob"].squeeze(0),
        expected,
    )
    assert diagnostics["mean_depth"].item() == 0.0
    torch.testing.assert_close(
        diagnostics["route_execution_mask"],
        torch.zeros(1, 1),
    )
    torch.testing.assert_close(
        diagnostics["route_regularizer_mask"],
        torch.zeros(1, 1),
    )
    torch.testing.assert_close(
        diagnostics["route_loads"],
        torch.zeros(NUM_OPTIONS),
    )
    torch.testing.assert_close(
        diagnostics["argmax_load"],
        torch.zeros(NUM_OPTIONS),
    )
    torch.testing.assert_close(
        diagnostics["balance_loss"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        diagnostics["z_loss"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        diagnostics["route_margin"],
        torch.tensor(0.0),
    )


def test_adaptive_eval_halt_skips_operator_execution() -> None:
    controller = _controller("adaptive_depth", microsteps=3)
    controller.eval()
    hidden_states, context = _inputs(batch_size=3)
    with torch.no_grad():
        controller.depth_policy[-1].bias.copy_(
            torch.tensor((-2.0, 2.0, -2.0))
        )
    call_count = 0

    def count_call(_module, _arguments, _output) -> None:
        nonlocal call_count
        call_count += 1

    handles = [
        operator.register_forward_hook(count_call)
        for operator in controller.operator_bank.operators
    ]
    try:
        output, diagnostics = controller(hidden_states, context=context)
    finally:
        for handle in handles:
            handle.remove()

    assert torch.equal(output, hidden_states)
    assert diagnostics["mean_depth"].item() == 0.0
    assert call_count == 0


@pytest.mark.parametrize(
    "mode",
    ("option_critic", "adaptive_depth", "branching"),
)
def test_eval_is_deterministic_and_does_not_consume_rng(mode: str) -> None:
    controller = _controller(mode)
    controller.eval()
    hidden_states, context = _inputs(batch_size=2)
    with torch.no_grad():
        for route_index, operator in enumerate(
            controller.operator_bank.operators
        ):
            operator.up.weight.fill_(0.005 * (route_index + 1))

    before = torch.random.get_rng_state().clone()
    first_output, first_diagnostics = controller(hidden_states, context=context)
    after_first = torch.random.get_rng_state().clone()
    second_output, second_diagnostics = controller(hidden_states, context=context)
    after_second = torch.random.get_rng_state().clone()

    assert torch.equal(before, after_first)
    assert torch.equal(before, after_second)
    torch.testing.assert_close(first_output, second_output, rtol=0, atol=0)
    for key in (
        "route_probabilities",
        "route_indices",
        "depths",
        "termination",
        "policy_log_prob",
        "value",
    ):
        torch.testing.assert_close(
            first_diagnostics[key],
            second_diagnostics[key],
            rtol=0,
            atol=0,
        )


def test_controller_matrices_use_muon_and_biases_use_auxiliary_adam() -> None:
    controller = _controller("branching")
    muon, auxiliary = split_muon_parameters(controller)
    names = {
        id(parameter): name
        for name, parameter in controller.named_parameters()
    }
    muon_names = {names[id(parameter)] for parameter in muon}
    auxiliary_names = {names[id(parameter)] for parameter in auxiliary}

    assert "policy.0.weight" in muon_names
    assert "policy.2.weight" in muon_names
    assert "value.0.weight" in muon_names
    assert "branch_compare.2.weight" in muon_names
    assert "operator_bank.operators.2.kernel" in muon_names
    assert "policy.0.bias" in auxiliary_names
    assert "option_embeddings" in auxiliary_names
