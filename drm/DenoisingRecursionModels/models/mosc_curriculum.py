"""Support-only masked-output subproblems for DRM curriculum RL.

The helpers in this module are deliberately independent of the trainer.  They
construct verifiable regions from known support outputs; callers remain
responsible for excluding evaluation-query labels and for annealing to the
ordinary fully masked inference state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


RegionKind = Literal["cell", "patch", "row", "column", "full"]


@dataclass(frozen=True)
class MaskedOutputSubproblem:
    """One batch of partially revealed support outputs and scoring masks."""

    input_tokens: torch.Tensor
    hidden_mask: torch.Tensor
    content_mask: torch.Tensor
    full_region_mask: torch.Tensor
    region_kind: RegionKind


@dataclass(frozen=True)
class MOSCRolloutContext:
    """Grouped fixed-hint tensors consumed by DRM rollout collection."""

    fixed_output_hints: torch.Tensor
    fixed_output_hint_mask: torch.Tensor
    hidden_mask: torch.Tensor
    region_kind: RegionKind


def curriculum_region_kind(step: int, total_steps: int) -> RegionKind:
    """Return the five-stage cell-to-full MOSC curriculum assignment.

    Integer arithmetic makes the schedule stable for short screens and gives
    the final update to the production-faithful, zero-reveal ``full`` stage.
    """

    if total_steps <= 0 or not 1 <= step <= total_steps:
        raise ValueError("MOSC step must be in [1, total_steps]")
    kinds: tuple[RegionKind, ...] = ("cell", "patch", "row", "column", "full")
    stage = min(4, (step * len(kinds) - 1) // total_steps)
    return kinds[stage]


def build_grouped_rollout_context(
    labels: torch.Tensor,
    *,
    group_size: int,
    mask_token_id: int,
    grid_size: int,
    region_kind: RegionKind,
    patch_cells: int = 4,
    generator: torch.Generator | None = None,
) -> MOSCRolloutContext:
    """Build candidate-aligned MOSC hints without revealing padding.

    ARC color tokens are 2--11, EOS is 1, and trainer padding is -100. Partial
    stages hide only content while exposing EOS shape actions. The ``full``
    stage hides content and EOS, exactly matching ordinary inference. Every
    candidate in a rollout group receives an identical region and context.
    """

    if labels.ndim != 2:
        raise ValueError("MOSC labels must have shape [prompt, cells]")
    if labels.shape[1] != grid_size * grid_size:
        raise ValueError("MOSC grid size must match the label sequence")
    if group_size <= 1:
        raise ValueError("MOSC group size must exceed one")
    content_mask = labels.ge(2) & labels.le(11)
    full_region_mask = labels.ne(-100)
    if not bool(content_mask.any(dim=1).all()):
        raise ValueError("every MOSC prompt must contain an ARC color cell")
    clean_tokens = torch.where(
        full_region_mask,
        labels,
        torch.zeros_like(labels),
    )
    subproblem = build_masked_output_subproblem(
        clean_tokens,
        content_mask,
        mask_token_id=mask_token_id,
        grid_size=grid_size,
        region_kind=region_kind,
        patch_cells=patch_cells,
        full_region_mask=full_region_mask,
        generator=generator,
    )
    # Only valid, revealed actions become fixed hints. Hidden actions remain
    # sampled; ignored padding is neither hinted nor scored.
    hint_mask = full_region_mask & ~subproblem.hidden_mask
    repeat = lambda value: value.repeat_interleave(group_size, dim=0).clone()
    grouped_hidden = repeat(subproblem.hidden_mask)
    grouped_hints = repeat(clean_tokens)
    grouped_hint_mask = repeat(hint_mask)
    if bool((grouped_hint_mask & grouped_hidden).any()):
        raise RuntimeError("MOSC revealed and hidden action masks overlap")
    if bool((grouped_hint_mask & repeat(~full_region_mask)).any()):
        raise RuntimeError("MOSC attempted to reveal ignored padding")
    return MOSCRolloutContext(
        fixed_output_hints=grouped_hints,
        fixed_output_hint_mask=grouped_hint_mask,
        hidden_mask=grouped_hidden,
        region_kind=region_kind,
    )


def mixed_answer_guided_hint_mask(
    grouped_hint_mask: torch.Tensor,
    *,
    group_size: int,
) -> torch.Tensor:
    """Mix answer-free and answer-guided candidates inside each group.

    The first half receives no revealed output context; the second half keeps
    the common MOSC hints. This is the ARC analogue of AG-GRPO's shared AF/AG
    advantage group. It requires an even group and identical base context so
    only the prespecified conditioning intervention differs.
    """

    if grouped_hint_mask.ndim != 2 or grouped_hint_mask.dtype != torch.bool:
        raise ValueError("grouped MOSC hint mask must be boolean [rows, cells]")
    if group_size <= 1 or group_size % 2:
        raise ValueError("mixed MOSC context requires an even group size")
    if grouped_hint_mask.shape[0] % group_size:
        raise ValueError("MOSC hint rows must form complete groups")
    shaped = grouped_hint_mask.reshape(
        -1,
        group_size,
        grouped_hint_mask.shape[1],
    )
    if not bool((shaped == shaped[:, :1]).all()):
        raise ValueError("MOSC candidates must share one base hint context")
    mixed = shaped.clone()
    mixed[:, : group_size // 2] = False
    return mixed.reshape_as(grouped_hint_mask)


def _draw_index(count: int, generator: torch.Generator | None) -> int:
    if count <= 0:
        raise ValueError("cannot sample from an empty set")
    return int(torch.randint(count, (), generator=generator, device="cpu"))


def _connected_patch(
    valid_grid: torch.Tensor,
    *,
    target_cells: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Grow a four-neighbour connected patch from a uniformly sampled cell."""

    valid_cpu = valid_grid.detach().to(device="cpu", dtype=torch.bool)
    coordinates = [tuple(map(int, item)) for item in torch.nonzero(valid_cpu)]
    if not coordinates:
        raise ValueError("every example must contain at least one valid cell")
    target = min(int(target_cells), len(coordinates))
    selected = {coordinates[_draw_index(len(coordinates), generator)]}
    valid_set = set(coordinates)
    while len(selected) < target:
        frontier: set[tuple[int, int]] = set()
        for row, column in selected:
            for candidate in (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            ):
                if candidate in valid_set and candidate not in selected:
                    frontier.add(candidate)
        if not frontier:
            raise ValueError(
                "selected valid-mask component is smaller than patch_cells"
            )
        ordered = sorted(frontier)
        selected.add(ordered[_draw_index(len(ordered), generator)])
    result = torch.zeros_like(valid_grid, dtype=torch.bool)
    for row, column in selected:
        result[row, column] = True
    return result


def sample_hidden_regions(
    content_mask: torch.Tensor,
    *,
    grid_size: int,
    region_kind: RegionKind,
    patch_cells: int = 4,
    full_region_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample nonempty hidden regions contained within each valid output grid.

    ``content_mask`` contains actual ARC color cells. ``full_region_mask`` may
    additionally contain EOS shape actions and is used only for ``full``; this
    lets partial curricula expose shape while the zero-reveal endpoint exactly
    masks the production action set. Sampling is performed on CPU for
    device-independent seeded reproducibility.
    """

    if content_mask.ndim != 2 or content_mask.dtype != torch.bool:
        raise ValueError("content_mask must be boolean with shape [batch, cells]")
    if grid_size <= 0 or content_mask.shape[1] != grid_size * grid_size:
        raise ValueError("grid_size must match the flattened cell count")
    if region_kind not in {"cell", "patch", "row", "column", "full"}:
        raise ValueError(f"unsupported MOSC region kind: {region_kind}")
    if patch_cells <= 0:
        raise ValueError("patch_cells must be positive")

    if full_region_mask is None:
        full_region_mask = content_mask
    if full_region_mask.shape != content_mask.shape or full_region_mask.dtype != torch.bool:
        raise ValueError("full_region_mask must be boolean and match content_mask")
    if bool((content_mask & ~full_region_mask).any()):
        raise ValueError("full_region_mask must contain every content cell")

    valid_cpu = content_mask.detach().to(device="cpu", dtype=torch.bool)
    full_cpu = full_region_mask.detach().to(device="cpu", dtype=torch.bool)
    hidden = torch.zeros_like(valid_cpu)
    for batch_index, flat_valid in enumerate(valid_cpu):
        if not bool(flat_valid.any()):
            raise ValueError("every example must contain at least one valid cell")
        grid = flat_valid.reshape(grid_size, grid_size)
        if region_kind == "full":
            region = full_cpu[batch_index].reshape(grid_size, grid_size).clone()
        elif region_kind == "cell":
            positions = torch.nonzero(flat_valid, as_tuple=False).flatten()
            region = torch.zeros_like(grid)
            flat_position = int(positions[_draw_index(len(positions), generator)])
            region.reshape(-1)[flat_position] = True
        elif region_kind == "patch":
            region = _connected_patch(
                grid,
                target_cells=patch_cells,
                generator=generator,
            )
        elif region_kind == "row":
            rows = torch.nonzero(grid.any(dim=1), as_tuple=False).flatten()
            row = int(rows[_draw_index(len(rows), generator)])
            region = torch.zeros_like(grid)
            region[row] = grid[row]
        else:
            columns = torch.nonzero(grid.any(dim=0), as_tuple=False).flatten()
            column = int(columns[_draw_index(len(columns), generator)])
            region = torch.zeros_like(grid)
            region[:, column] = grid[:, column]
        hidden[batch_index] = region.reshape(-1)

    eligible = full_cpu if region_kind == "full" else valid_cpu
    if bool((hidden & ~eligible).any()) or not bool(hidden.any(dim=1).all()):
        raise RuntimeError("MOSC region construction violated its mask contract")
    return hidden.to(device=content_mask.device)


def build_masked_output_subproblem(
    clean_tokens: torch.Tensor,
    content_mask: torch.Tensor,
    *,
    mask_token_id: int,
    grid_size: int,
    region_kind: RegionKind,
    patch_cells: int = 4,
    full_region_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> MaskedOutputSubproblem:
    """Hide one sampled support-output region and reveal all other valid cells."""

    if clean_tokens.ndim != 2 or clean_tokens.shape != content_mask.shape:
        raise ValueError("clean_tokens and content_mask must share [batch, cells]")
    if mask_token_id < 0:
        raise ValueError("mask_token_id must be nonnegative")
    hidden = sample_hidden_regions(
        content_mask,
        grid_size=grid_size,
        region_kind=region_kind,
        patch_cells=patch_cells,
        full_region_mask=full_region_mask,
        generator=generator,
    )
    inputs = torch.where(
        hidden,
        torch.full_like(clean_tokens, int(mask_token_id)),
        clean_tokens,
    )
    return MaskedOutputSubproblem(
        input_tokens=inputs,
        hidden_mask=hidden,
        content_mask=content_mask.clone(),
        full_region_mask=(
            content_mask.clone()
            if full_region_mask is None
            else full_region_mask.clone()
        ),
        region_kind=region_kind,
    )


def masked_region_rewards(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    hidden_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return hidden-region exact reward and hidden-cell accuracy per example."""

    if predictions.ndim != 2 or predictions.shape != targets.shape:
        raise ValueError("predictions and targets must share [batch, cells]")
    if hidden_mask.shape != predictions.shape or hidden_mask.dtype != torch.bool:
        raise ValueError("hidden_mask must be boolean and match predictions")
    counts = hidden_mask.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("every example must score at least one hidden cell")
    correct = predictions.eq(targets) & hidden_mask
    exact = (correct.sum(dim=1) == counts).to(torch.float32)
    cell = correct.sum(dim=1).to(torch.float32) / counts.to(torch.float32)
    return exact, cell


def grouped_masked_subproblem_advantages(
    rewards: torch.Tensor,
    hidden_mask: torch.Tensor,
    group_keys: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Center rewards only within identical context-and-region rollout groups.

    ``group_keys`` is caller-defined integer metadata such as
    ``[task_id, augmented_view_id, region_kind_id, region_seed]``.  This
    function additionally compares the complete hidden masks, so a key
    collision cannot mix different subproblems.
    """

    if rewards.ndim != 1 or not bool(torch.isfinite(rewards).all()):
        raise ValueError("rewards must be a finite one-dimensional tensor")
    if group_size <= 1 or rewards.numel() % group_size:
        raise ValueError("reward rows must form complete groups of size > 1")
    if (
        hidden_mask.ndim != 2
        or hidden_mask.shape[0] != rewards.shape[0]
        or hidden_mask.dtype != torch.bool
    ):
        raise ValueError("hidden_mask must be boolean with shape [rows, cells]")
    if group_keys.ndim != 2 or group_keys.shape[0] != rewards.shape[0]:
        raise ValueError("group_keys must have shape [rows, key_fields]")
    if group_keys.shape[1] == 0:
        raise ValueError("group_keys must contain at least one field")

    grouped_rewards = rewards.to(torch.float32).reshape(-1, group_size)
    grouped_masks = hidden_mask.reshape(-1, group_size, hidden_mask.shape[1])
    grouped_keys = group_keys.reshape(-1, group_size, group_keys.shape[1])
    if not bool((grouped_masks == grouped_masks[:, :1]).all()):
        raise ValueError("every rollout group must share one hidden region")
    if not bool((grouped_keys == grouped_keys[:, :1]).all()):
        raise ValueError("every rollout group must share one task/view/region key")

    advantages = grouped_rewards - grouped_rewards.mean(dim=1, keepdim=True)
    active = grouped_rewards.amax(dim=1) > grouped_rewards.amin(dim=1)
    any_positive = grouped_rewards.gt(0).any(dim=1)
    all_positive = grouped_rewards.gt(0).all(dim=1)
    metrics = {
        "mosc_group_reward_std": grouped_rewards.std(dim=1, correction=0).mean().detach(),
        "mosc_active_group_fraction": active.to(torch.float32).mean().detach(),
        "mosc_all_wrong_group_fraction": (~any_positive).to(torch.float32).mean().detach(),
        "mosc_mixed_group_fraction": (any_positive & ~all_positive).to(torch.float32).mean().detach(),
        "mosc_all_correct_group_fraction": all_positive.to(torch.float32).mean().detach(),
    }
    return advantages.reshape_as(rewards).detach(), active.detach(), metrics


def masked_subproblem_action_coefficients(
    advantages: torch.Tensor,
    hidden_mask: torch.Tensor,
) -> torch.Tensor:
    """Broadcast each rollout advantage only to its hidden output cells."""

    if advantages.ndim != 1 or hidden_mask.ndim != 2:
        raise ValueError("advantages and hidden_mask must be [rows] and [rows,cells]")
    if hidden_mask.shape[0] != advantages.shape[0] or hidden_mask.dtype != torch.bool:
        raise ValueError("hidden_mask must be boolean and match advantage rows")
    if not bool(hidden_mask.any(dim=1).all()):
        raise ValueError("every subproblem must contain a hidden action")
    return advantages.detach().to(torch.float32).unsqueeze(1) * hidden_mask.to(torch.float32)
