"""Factorized typed workspace with a shared categorical value bottleneck."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class FactorizedTypedWorkspace(nn.Module):
    """Separate control, position, and value channels for typed grid programs.

    The value classifier cannot observe control or position channels. READ,
    COMPARE, and WRITE share its categorical state, making equality an explicit
    identity operation instead of an unrestricted learned latent transform.
    """

    OPCODES = ("read", "compare", "write", "halt")
    READ_OPCODE = 0
    COMPARE_OPCODE = 1
    WRITE_OPCODE = 2
    HALT_OPCODE = 3

    def __init__(
        self,
        *,
        control_size: int,
        position_size: int,
        value_size: int,
        grid_tokens: int,
        num_values: int,
        num_tokens: int,
        rank: int,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        dimensions = (
            control_size,
            position_size,
            value_size,
            grid_tokens,
            num_values,
            num_tokens,
            rank,
        )
        if any(value <= 0 for value in dimensions):
            raise ValueError("all factorized workspace dimensions must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.control_size = control_size
        self.position_size = position_size
        self.value_size = value_size
        self.hidden_size = control_size + position_size + value_size
        self.grid_tokens = grid_tokens
        self.num_values = num_values
        self.num_tokens = num_tokens
        self.rank = rank
        self.temperature = temperature
        self.num_opcodes = len(self.OPCODES)

        slot = torch.arange(num_tokens, dtype=torch.float32).unsqueeze(1)
        channel = torch.arange(control_size, dtype=torch.float32).unsqueeze(0)
        phase = slot * torch.exp(-channel / max(control_size, 1))
        self.control_seeds = nn.Parameter(0.02 * torch.cos(phase))
        self.task_control_init = nn.Linear(control_size, control_size, bias=False)
        self.microstep_embedding = nn.Embedding(2, control_size)
        policy_hidden = max(64, rank)
        self.opcode_policy = nn.Sequential(
            nn.Linear(3 * control_size, policy_hidden),
            nn.GELU(),
            nn.Linear(policy_hidden, self.num_opcodes),
        )
        self.control_updates = nn.Parameter(
            torch.zeros(self.num_opcodes, control_size)
        )

        self.position_key = nn.Linear(position_size, rank, bias=False)
        self.source_query = nn.Linear(position_size, rank, bias=False)
        self.target_query = nn.Linear(position_size, rank, bias=False)

        self.cell_value_classifier = nn.Linear(
            value_size, num_values, bias=True
        )
        self.value_decoder = nn.Linear(num_values, value_size, bias=False)
        self.equality_logit_scale = nn.Parameter(torch.tensor(12.0))

        with torch.no_grad():
            self.opcode_policy[-1].weight.zero_()
            self.opcode_policy[-1].bias.zero_()

    @property
    def control_slice(self) -> slice:
        return slice(0, self.control_size)

    @property
    def position_slice(self) -> slice:
        return slice(self.control_size, self.control_size + self.position_size)

    @property
    def value_slice(self) -> slice:
        return slice(self.control_size + self.position_size, self.hidden_size)

    def _validate_cells(self, cells: torch.Tensor) -> None:
        if cells.ndim != 3 or cells.shape[1:] != (
            self.grid_tokens,
            self.hidden_size,
        ):
            raise ValueError(
                "cells must have shape "
                f"[batch, {self.grid_tokens}, {self.hidden_size}]"
            )

    def initialize(
        self, cells: torch.Tensor, task_control: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_cells(cells)
        if task_control.shape != (cells.shape[0], self.control_size):
            raise ValueError("task_control must have shape [batch, control_size]")
        compiled = self.task_control_init(task_control).unsqueeze(1)
        control = compiled + self.control_seeds.unsqueeze(0).to(compiled.dtype)
        value_logits = cells.new_zeros(
            (cells.shape[0], self.num_tokens, self.num_values)
        )
        return control, value_logits

    def _choices(
        self,
        logits: torch.Tensor,
        *,
        microstep: int,
        teacher_opcode_indices: torch.Tensor | None,
        forced_opcode: int | None,
        forced_write_token: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = torch.softmax(logits / self.temperature, dim=-1)
        if teacher_opcode_indices is not None:
            if teacher_opcode_indices.shape != logits.shape[:-1]:
                raise ValueError(
                    "teacher opcode indices must have shape [batch, tokens]"
                )
            if bool(
                ((teacher_opcode_indices < 0) | (teacher_opcode_indices >= 4)).any()
            ):
                raise ValueError("teacher opcode index is out of range")
            if forced_opcode is not None or forced_write_token is not None:
                raise ValueError("teacher opcodes cannot be combined with forced opcodes")
            selected = teacher_opcode_indices.to(logits.device, torch.long)
        elif forced_write_token is not None:
            if not 0 <= forced_write_token < self.num_tokens:
                raise ValueError("forced write token is out of range")
            if forced_opcode is not None:
                raise ValueError("forced opcode and forced write token conflict")
            selected = torch.full(
                logits.shape[:-1],
                self.HALT_OPCODE,
                device=logits.device,
                dtype=torch.long,
            )
            selected[:, forced_write_token] = self.WRITE_OPCODE
        elif forced_opcode is not None:
            if not 0 <= forced_opcode < self.num_opcodes:
                raise ValueError("forced opcode is out of range")
            selected = torch.full(
                logits.shape[:-1],
                forced_opcode,
                device=logits.device,
                dtype=torch.long,
            )
        else:
            slots = torch.arange(self.num_tokens, device=logits.device)
            preferred = (slots + microstep) % self.num_opcodes
            tie_break = F.one_hot(preferred, self.num_opcodes).to(logits.dtype)
            selected = (logits + 1e-6 * tie_break.unsqueeze(0)).argmax(-1)
        hard = F.one_hot(selected, self.num_opcodes).to(probabilities.dtype)
        if self.training:
            hard = hard + probabilities - probabilities.detach()
        return hard, selected

    def step(
        self,
        cells: torch.Tensor,
        control: torch.Tensor,
        value_logits: torch.Tensor,
        task_control: torch.Tensor,
        source_position: torch.Tensor,
        target_position: torch.Tensor,
        *,
        microstep: int,
        teacher_opcode_indices: torch.Tensor | None = None,
        forced_opcode: int | None = None,
        forced_write_token: int | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        self._validate_cells(cells)
        batch_size = cells.shape[0]
        if control.shape != (batch_size, self.num_tokens, self.control_size):
            raise ValueError("control state has the wrong shape")
        if value_logits.shape != (batch_size, self.num_tokens, self.num_values):
            raise ValueError("value state has the wrong shape")
        if task_control.shape != (batch_size, self.control_size):
            raise ValueError("task_control has the wrong shape")
        expected_position = (batch_size, self.position_size)
        if source_position.shape != expected_position:
            raise ValueError("source_position has the wrong shape")
        if target_position.shape != expected_position:
            raise ValueError("target_position has the wrong shape")
        if microstep not in (0, 1):
            raise ValueError("factorized curriculum supports microsteps 0 and 1")

        task = task_control.unsqueeze(1).expand(-1, self.num_tokens, -1)
        micro = self.microstep_embedding.weight[microstep].view(1, 1, -1)
        micro = micro.expand(batch_size, self.num_tokens, -1)
        opcode_logits = self.opcode_policy(torch.cat((control, task, micro), -1))
        choices, selected = self._choices(
            opcode_logits,
            microstep=microstep,
            teacher_opcode_indices=teacher_opcode_indices,
            forced_opcode=forced_opcode,
            forced_write_token=forced_write_token,
        )

        cell_positions = cells[..., self.position_slice]
        keys = self.position_key(cell_positions).to(torch.float32)
        query_input = source_position if microstep == 0 else target_position
        query_layer = self.source_query if microstep == 0 else self.target_query
        query = query_layer(query_input).to(torch.float32)
        queries = query.unsqueeze(1).expand(-1, self.num_tokens, -1)
        pointer_logits = torch.einsum("bkr,btr->bkt", queries, keys)
        pointer_logits = pointer_logits / math.sqrt(self.rank)
        pointer_probabilities = torch.softmax(pointer_logits, dim=-1)

        cell_values = cells[..., self.value_slice]
        cell_value_logits = self.cell_value_classifier(cell_values)
        cell_value_probabilities = torch.softmax(cell_value_logits, dim=-1)
        pointed_probabilities = torch.einsum(
            "bkt,btv->bkv", pointer_probabilities, cell_value_probabilities
        )
        pointed_logits = pointed_probabilities.clamp_min(1e-9).log()

        read_mask = choices[..., self.READ_OPCODE].unsqueeze(-1)
        next_value_logits = value_logits + read_mask * (
            pointed_logits - value_logits
        )
        stored_probabilities = torch.softmax(next_value_logits, dim=-1)
        equality_probability = (
            stored_probabilities * pointed_probabilities
        ).sum(dim=-1)
        equality_logits = self.equality_logit_scale.clamp(1.0, 30.0) * torch.stack(
            (1.0 - equality_probability, equality_probability), dim=-1
        )

        control_delta = torch.einsum(
            "bko,oh->bkh", choices, self.control_updates
        )
        next_control = control + control_delta

        decoded_values = self.value_decoder(stored_probabilities)
        pointed_value_vectors = torch.einsum(
            "bkt,btd->bkd", pointer_probabilities.to(cell_values.dtype), cell_values
        )
        write_delta = decoded_values - pointed_value_vectors
        write_mask = choices[..., self.WRITE_OPCODE].unsqueeze(-1)
        token_write = write_mask * write_delta
        value_residual = torch.einsum(
            "bkt,bkd->btd", pointer_probabilities.to(token_write.dtype), token_write
        )
        zeros_control = cells.new_zeros(
            (batch_size, self.grid_tokens, self.control_size)
        )
        zeros_position = cells.new_zeros(
            (batch_size, self.grid_tokens, self.position_size)
        )
        residual = torch.cat((zeros_control, zeros_position, value_residual), -1)

        diagnostics = {
            "opcode_logits": opcode_logits.to(torch.float32),
            "opcode_probabilities": torch.softmax(
                opcode_logits.to(torch.float32) / self.temperature, dim=-1
            ),
            "opcode_indices": selected,
            "pointer_probabilities": pointer_probabilities,
            "cell_value_logits": cell_value_logits,
            "pointed_value_logits": pointed_logits,
            "equality_logits": equality_logits,
            "write_value_vectors": decoded_values,
            "residual_rms": residual.to(torch.float32).square().mean().sqrt(),
        }
        return next_control, next_value_logits, residual, diagnostics
