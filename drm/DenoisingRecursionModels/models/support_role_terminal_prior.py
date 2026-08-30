"""Terminal ARC logit prior from a frozen support-grounded role binder."""

from __future__ import annotations

import math
from pathlib import Path
import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from models.support_role_binder import SupportRoleBinder
from support_spatial_data import (
    component_selected,
    component_signature,
    connected_components,
)


class SupportRoleTerminalPrior(nn.Module):
    """Map support color transitions through the frozen factorized bottleneck."""

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        mask_token_id: int,
        synthetic_checkpoint: str | Path,
        binder_checkpoint: str | Path,
        force_zero: bool = False,
        color_token_start: int = 2,
        num_colors: int = 10,
        probability_floor: float = 1e-6,
        mask_mode: str = "dense",
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or vocab_size <= 0:
            raise ValueError("hidden and vocabulary sizes must be positive")
        if color_token_start + num_colors > vocab_size:
            raise ValueError("color token range exceeds vocabulary")
        if not 0 < probability_floor < 1:
            raise ValueError("probability_floor must be between zero and one")
        binder_path = Path(binder_checkpoint)
        if not binder_path.is_file():
            raise FileNotFoundError(f"role-binder checkpoint not found: {binder_path}")
        payload = torch.load(binder_path, map_location="cpu", weights_only=False)
        self.binder = SupportRoleBinder(synthetic_checkpoint)
        incompatibility = self.binder.load_state_dict(
            payload["binder_state"], strict=False
        )
        expected_missing = {
            f"factorized_core.{name}"
            for name in self.binder.factorized_core.state_dict()
        }
        if set(incompatibility.missing_keys) != expected_missing or incompatibility.unexpected_keys:
            raise ValueError(
                "incompatible role-binder state: "
                f"missing={incompatibility.missing_keys}, "
                f"unexpected={incompatibility.unexpected_keys}"
            )
        self.binder.requires_grad_(False)
        self.support_role_terminal_gain = nn.Parameter(torch.zeros(()))
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.force_zero = force_zero
        self.color_token_start = color_token_start
        self.num_colors = num_colors
        self.color_token_end = color_token_start + num_colors
        self.num_roles = self.binder.num_roles
        self.probability_floor = probability_floor
        if mask_mode not in {
            "dense",
            "compiled",
            "position_scrambled",
            "support_scrambled",
        }:
            raise ValueError(f"unknown terminal mask mode: {mask_mode}")
        self.mask_mode = mask_mode
        self._compiled_mask_cache: dict[str, tuple[torch.Tensor, float]] = {}

    def _is_color(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens >= self.color_token_start) & (tokens < self.color_token_end)

    def _raw_transition_counts(
        self,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = support_inputs.shape[0]
        input_colors = self._is_color(support_inputs)
        output_colors = self._is_color(support_labels)
        aligned = (input_colors == output_colors).all(-1) & support_mask.bool()
        valid = aligned.unsqueeze(-1) & input_colors & output_colors
        source = (support_inputs.long() - self.color_token_start).clamp(
            0, self.num_colors - 1
        )
        target = (support_labels.long() - self.color_token_start).clamp(
            0, self.num_colors - 1
        )
        pair_ids = source * self.num_colors + target
        safe_ids = torch.where(valid, pair_ids, torch.zeros_like(pair_ids))
        counts = torch.zeros(
            batch_size,
            self.num_colors * self.num_colors,
            device=support_inputs.device,
            dtype=torch.float32,
        )
        counts.scatter_add_(
            1,
            safe_ids.reshape(batch_size, -1),
            valid.reshape(batch_size, -1).float(),
        )
        return counts.view(batch_size, self.num_colors, self.num_colors)

    def _role_order(
        self,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        query_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = query_inputs.shape[0]
        sequence = torch.cat(
            (
                support_inputs.reshape(batch_size, -1),
                support_labels.reshape(batch_size, -1),
                query_inputs,
            ),
            dim=1,
        )
        length = sequence.shape[1]
        positions = torch.arange(length, device=sequence.device).view(1, 1, -1)
        raw_colors = (
            torch.arange(self.num_colors, device=sequence.device).view(1, -1, 1)
            + self.color_token_start
        )
        occurrences = sequence.unsqueeze(1) == raw_colors
        sentinel = torch.full_like(positions, length)
        first = torch.where(occurrences, positions, sentinel).amin(-1)
        order = torch.argsort(first, dim=-1, stable=True)
        role_to_color = order[:, : self.num_roles]
        active = first.gather(1, role_to_color) < length
        # Evaluation pads the final incomplete batch with blank examples. Give
        # those internal rows one dummy role so the shared binder has a valid
        # softmax domain; ``source_known`` remains false and zeros the external
        # logit prior exactly.
        empty = ~active.any(dim=-1)
        active[empty, 0] = True
        color_to_role = torch.full(
            (batch_size, self.num_colors),
            -1,
            device=sequence.device,
            dtype=torch.long,
        )
        role_ids = torch.arange(self.num_roles, device=sequence.device).view(1, -1)
        color_to_role.scatter_(1, role_to_color, role_ids.expand(batch_size, -1))
        return role_to_color, color_to_role, active

    def _geometry_features(
        self,
        query_inputs: torch.Tensor,
        source_raw: torch.Tensor,
        source_change_rate: torch.Tensor,
        source_total: torch.Tensor,
        context_total: torch.Tensor,
        source_frequency: torch.Tensor,
        context_changed_rate: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, token_count = query_inputs.shape
        side = math.isqrt(token_count)
        indices = torch.arange(token_count, device=query_inputs.device)
        rows = indices // max(side, 1)
        columns = indices % max(side, 1)
        if side * side == token_count:
            grid = query_inputs.view(batch_size, side, side)
            same_sum = torch.zeros_like(query_inputs, dtype=torch.float32)
            neighbor_count = torch.zeros_like(query_inputs, dtype=torch.float32)
            for delta_row, delta_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                shifted = torch.roll(grid, shifts=(delta_row, delta_column), dims=(1, 2))
                valid = torch.ones_like(grid, dtype=torch.bool)
                if delta_row == 1:
                    valid[:, 0] = False
                elif delta_row == -1:
                    valid[:, -1] = False
                if delta_column == 1:
                    valid[:, :, 0] = False
                elif delta_column == -1:
                    valid[:, :, -1] = False
                same_sum += ((shifted == grid) & valid).view(batch_size, -1).float()
                neighbor_count += valid.view(batch_size, -1).float()
            same_neighbor = same_sum / neighbor_count.clamp_min(1)
            border = (
                (rows == 0)
                | (rows == side - 1)
                | (columns == 0)
                | (columns == side - 1)
            ).float()
            row_fraction = rows.float() / max(side - 1, 1)
            column_fraction = columns.float() / max(side - 1, 1)
        else:
            same_neighbor = torch.zeros_like(query_inputs, dtype=torch.float32)
            border = torch.zeros(token_count, device=query_inputs.device)
            row_fraction = torch.zeros(token_count, device=query_inputs.device)
            column_fraction = indices.float() / max(token_count - 1, 1)
        query_valid = self._is_color(query_inputs)
        query_counts = torch.zeros(
            batch_size,
            self.num_colors,
            device=query_inputs.device,
            dtype=torch.float32,
        )
        query_counts.scatter_add_(1, source_raw, query_valid.float())
        query_frequency = query_counts.gather(1, source_raw) / query_valid.float().sum(
            -1, keepdim=True
        ).clamp_min(1)
        log_source = torch.log1p(source_total) / torch.log1p(context_total).clamp_min(1e-6)
        return torch.stack(
            (
                source_change_rate,
                log_source,
                source_frequency,
                same_neighbor,
                query_frequency,
                border.view(1, -1).expand(batch_size, -1),
                row_fraction.view(1, -1).expand(batch_size, -1),
                column_fraction.view(1, -1).expand(batch_size, -1),
                context_changed_rate.expand(-1, token_count),
            ),
            dim=-1,
        )

    def _raw_grid(self, tokens: torch.Tensor) -> list[list[int]]:
        token_count = int(tokens.numel())
        side = math.isqrt(token_count)
        if side * side != token_count:
            return []
        values = tokens.reshape(side, side)
        valid = self._is_color(values)
        if not bool(valid.any()):
            return []
        rows, columns = valid.nonzero(as_tuple=True)
        height = int(rows.max()) + 1
        width = int(columns.max()) + 1
        cropped = values[:height, :width]
        if not bool(self._is_color(cropped).all()):
            return []
        return (cropped.long() - self.color_token_start).tolist()

    def _single_compiled_mask(
        self,
        query: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        digest = hashlib.sha256()
        for tensor in (query, support_inputs, support_labels, support_mask):
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        digest.update(self.mask_mode.encode("ascii"))
        key = digest.hexdigest()
        cached = self._compiled_mask_cache.get(key)
        if cached is not None:
            return cached[0].clone(), cached[1]
        token_count = int(query.numel())
        side = math.isqrt(token_count)
        result = torch.zeros(token_count, dtype=torch.float32)
        query_grid = self._raw_grid(query)
        if not query_grid:
            value = (result, 0.0)
            self._compiled_mask_cache[key] = value
            return result.clone(), 0.0
        valid_pairs: list[tuple[list[list[int]], list[list[int]]]] = []
        for index in range(support_inputs.shape[0]):
            if not bool(support_mask[index]):
                continue
            input_grid = self._raw_grid(support_inputs[index])
            output_grid = self._raw_grid(support_labels[index])
            if input_grid and output_grid and (
                len(input_grid), len(input_grid[0])
            ) == (len(output_grid), len(output_grid[0])):
                valid_pairs.append((input_grid, output_grid))
        sequence: list[int] = []
        for input_grid, output_grid in valid_pairs:
            sequence.extend(value for row in input_grid for value in row)
            sequence.extend(value for row in output_grid for value in row)
        sequence.extend(value for row in query_grid for value in row)
        colors: list[int] = []
        for value in sequence:
            if value not in colors:
                colors.append(value)
        color_to_role = {color: index for index, color in enumerate(colors)}
        support: dict[tuple[int, str, str], list[bool]] = {}
        for input_grid, output_grid in valid_pairs:
            components = connected_components(input_grid)
            for component in components:
                signature = component_signature(
                    component, components, color_to_role
                )
                support.setdefault(signature, []).append(
                    component_selected(component, input_grid, output_grid)
                )
        query_components = connected_components(query_grid)
        compiled_bits: list[bool] = []
        for component in query_components:
            values = support.get(
                component_signature(component, query_components, color_to_role), []
            )
            compiled_bits.append(
                bool(values) and all(value == values[0] for value in values) and values[0]
            )
        selected_density = sum(compiled_bits) / max(len(compiled_bits), 1)
        bits = list(compiled_bits)
        if self.mask_mode == "support_scrambled" and len(bits) > 1:
            bits = bits[-1:] + bits[:-1]
        height, width = len(query_grid), len(query_grid[0])
        grid_mask = torch.zeros((height, width), dtype=torch.float32)
        for component, selected in zip(query_components, bits):
            if selected:
                for row, column in component.cells:
                    grid_mask[row, column] = 1
        if self.mask_mode == "position_scrambled":
            grid_mask = torch.roll(grid_mask, shifts=(1, 1), dims=(0, 1))
        result_grid = result.reshape(side, side)
        result_grid[:height, :width] = grid_mask
        value = (result.clone(), selected_density)
        self._compiled_mask_cache[key] = value
        return result, selected_density

    def _compiled_mask(
        self,
        query_inputs: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mask_mode == "dense":
            mask = self._is_color(query_inputs).float()
            return mask.unsqueeze(-1), mask.new_tensor(1.0)
        masks: list[torch.Tensor] = []
        densities: list[float] = []
        for index in range(query_inputs.shape[0]):
            mask, density = self._single_compiled_mask(
                query_inputs[index],
                support_inputs[index],
                support_labels[index],
                support_mask[index],
            )
            masks.append(mask)
            densities.append(density)
        mask = torch.stack(masks).to(query_inputs.device)
        return mask.unsqueeze(-1), mask.new_tensor(densities).mean()

    def logit_delta(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if hidden_states.ndim != 3 or hidden_states.shape[:2] != query_inputs.shape:
            raise ValueError("hidden states and query inputs have incompatible shapes")
        if support_inputs.shape != support_labels.shape or support_inputs.ndim != 3:
            raise ValueError("support tensors must have shape [batch, supports, tokens]")
        counts = self._raw_transition_counts(
            support_inputs, support_labels, support_mask
        )
        role_to_color, color_to_role, active = self._role_order(
            support_inputs, support_labels, query_inputs
        )
        batch_size, token_count = query_inputs.shape
        batch = torch.arange(batch_size, device=query_inputs.device).view(-1, 1, 1)
        source_colors = role_to_color.unsqueeze(2).expand(-1, -1, self.num_roles)
        target_colors = role_to_color.unsqueeze(1).expand(-1, self.num_roles, -1)
        role_counts = counts[batch, source_colors, target_colors]
        input_counts_raw = counts.sum(-1)
        output_counts_raw = counts.sum(-2)
        input_counts = input_counts_raw.gather(1, role_to_color)
        output_counts = output_counts_raw.gather(1, role_to_color)
        context_total = counts.sum((1, 2), keepdim=True).view(batch_size, 1)
        context_changed = counts.sum((1, 2)) - counts.diagonal(dim1=1, dim2=2).sum(1)
        context_changed_rate = (context_changed / context_total.squeeze(1).clamp_min(1)).view(
            batch_size, 1
        )

        query_valid = self._is_color(query_inputs)
        source_raw = (query_inputs.long() - self.color_token_start).clamp(
            0, self.num_colors - 1
        )
        source_role = color_to_role.gather(1, source_raw)
        source_known = query_valid & (source_role >= 0)
        safe_source_role = source_role.clamp(0, self.num_roles - 1)
        gather_rows = safe_source_role.unsqueeze(-1).expand(-1, -1, self.num_roles)
        source_transitions = role_counts.gather(1, gather_rows)
        source_total = source_transitions.sum(-1)
        candidate_probability = source_transitions / source_total.unsqueeze(-1).clamp_min(1)
        input_total = input_counts.sum(-1, keepdim=True).clamp_min(1)
        output_total = output_counts.sum(-1, keepdim=True).clamp_min(1)
        input_frequency = input_counts / input_total
        output_frequency = output_counts / output_total
        source_frequency = input_frequency.gather(1, safe_source_role)
        identity_count = source_transitions.gather(
            2, safe_source_role.unsqueeze(-1)
        ).squeeze(-1)
        source_change_rate = 1 - identity_count / source_total.clamp_min(1)
        nonzero = source_transitions > 0
        deterministic = nonzero.sum(-1, keepdim=True) == 1
        candidate_roles = torch.arange(self.num_roles, device=query_inputs.device).view(
            1, 1, -1
        )
        identity = candidate_roles == safe_source_role.unsqueeze(-1)
        log_count = torch.log1p(source_transitions) / torch.log1p(
            context_total
        ).clamp_min(1e-6).unsqueeze(-1)
        candidate = torch.stack(
            (
                log_count,
                candidate_probability,
                identity.float(),
                input_frequency.unsqueeze(1).expand(-1, token_count, -1),
                output_frequency.unsqueeze(1).expand(-1, token_count, -1),
                (output_frequency - input_frequency).unsqueeze(1).expand(-1, token_count, -1),
                source_frequency.unsqueeze(-1).expand(-1, -1, self.num_roles),
                source_change_rate.unsqueeze(-1).expand(-1, -1, self.num_roles),
                (deterministic & nonzero).float(),
                active.unsqueeze(1).expand(-1, token_count, -1).float(),
            ),
            dim=-1,
        )
        change_features = self._geometry_features(
            query_inputs,
            source_raw,
            source_change_rate,
            source_total,
            context_total,
            source_frequency,
            context_changed_rate,
        )
        flat_output = self.binder(
            candidate.reshape(-1, self.num_roles, 10),
            change_features.reshape(-1, 9),
            active.unsqueeze(1)
            .expand(-1, token_count, -1)
            .reshape(-1, self.num_roles),
        )
        bottleneck = torch.softmax(flat_output["bottleneck_logits"], -1).view(
            batch_size, token_count, self.num_roles
        )
        change_probability = flat_output["change_logits"].sigmoid().view(
            batch_size, token_count, 1
        )
        identity_distribution = F.one_hot(
            safe_source_role, self.num_roles
        ).float()
        role_probability = (
            change_probability * bottleneck
            + (1 - change_probability) * identity_distribution
        )
        role_probability = torch.where(
            source_known.unsqueeze(-1), role_probability, identity_distribution
        )
        raw_probability = torch.zeros(
            batch_size,
            token_count,
            self.num_colors,
            device=query_inputs.device,
            dtype=torch.float32,
        )
        raw_probability.scatter_add_(
            2,
            role_to_color.unsqueeze(1).expand(-1, token_count, -1),
            role_probability * active.unsqueeze(1).float(),
        )
        log_prior = raw_probability.clamp_min(self.probability_floor).log()
        log_prior = log_prior - log_prior.mean(-1, keepdim=True)
        log_prior = torch.where(
            source_known.unsqueeze(-1), log_prior, torch.zeros_like(log_prior)
        )
        compiled_mask, selected_component_density = self._compiled_mask(
            query_inputs, support_inputs, support_labels, support_mask
        )
        log_prior = log_prior * compiled_mask
        effective_gain = (
            self.support_role_terminal_gain.new_zeros(())
            if self.force_zero
            else 4 * torch.tanh(self.support_role_terminal_gain)
        )
        color_delta = effective_gain * log_prior
        delta = F.pad(
            color_delta,
            (self.color_token_start, self.vocab_size - self.color_token_end),
        )
        diagnostics = {
            "effective_gain": effective_gain.detach().float(),
            "prior_rms": delta.detach().float().square().mean().sqrt(),
            "seen_transition_fraction": (
                ((source_total > 0) & source_known).float().sum()
                / query_valid.float().sum().clamp_min(1)
            ),
            "change_probability": change_probability.detach().float().mean(),
            "mask_density": compiled_mask.detach().float().mean(),
            "selected_component_density": selected_component_density.detach().float(),
        }
        return delta.to(hidden_states.dtype), diagnostics
