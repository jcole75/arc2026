"""ARC adapter wrapper for a frozen synthetic factorized workspace."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from models.factorized_typed_workspace import FactorizedTypedWorkspace
from models.layers import CastedLinear


class AlignedFactorizedWorkspace(nn.Module):
    """Drop-in active-token workspace with trainable representation adapters."""

    OPCODES = FactorizedTypedWorkspace.OPCODES
    READ_OPCODE = FactorizedTypedWorkspace.READ_OPCODE
    COMPARE_OPCODE = FactorizedTypedWorkspace.COMPARE_OPCODE
    WRITE_OPCODE = FactorizedTypedWorkspace.WRITE_OPCODE
    HALT_OPCODE = FactorizedTypedWorkspace.HALT_OPCODE

    def __init__(
        self,
        *,
        hidden_size: int,
        grid_tokens: int,
        num_tokens: int,
        rank: int,
        pretrained_checkpoint: str,
        temperature: float = 1.0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        checkpoint_path = Path(pretrained_checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"factorized workspace checkpoint not found: {checkpoint_path}"
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = payload.get("config", {})
        expected = {
            "control_size": 128,
            "position_size": 64,
            "value_size": 64,
            "num_tokens": num_tokens,
            "rank": rank,
            "num_values": 8,
        }
        mismatches = {
            key: (config.get(key), value)
            for key, value in expected.items()
            if config.get(key) != value
        }
        if mismatches:
            raise ValueError(f"incompatible factorized checkpoint: {mismatches}")
        self.hidden_size = hidden_size
        self.grid_tokens = grid_tokens
        self.num_tokens = num_tokens
        self.rank = rank
        self.norm_eps = norm_eps
        self.num_opcodes = len(self.OPCODES)
        self.factorized_core = FactorizedTypedWorkspace(
            control_size=128,
            position_size=64,
            value_size=64,
            grid_tokens=grid_tokens,
            num_values=8,
            num_tokens=num_tokens,
            rank=rank,
            temperature=temperature,
        )
        self.factorized_core.load_state_dict(payload["workspace"], strict=True)
        self.factorized_core.requires_grad_(False)

        self.alignment_cell_position = CastedLinear(hidden_size, 64, bias=True)
        self.alignment_cell_value = CastedLinear(2 * hidden_size, 64, bias=True)
        self.alignment_task_control = CastedLinear(hidden_size, 128, bias=True)
        self.alignment_source_position = CastedLinear(hidden_size, 64, bias=True)
        self.alignment_target_position = CastedLinear(hidden_size, 64, bias=True)
        self.alignment_write_output = CastedLinear(64, hidden_size, bias=False)
        with torch.no_grad():
            self.alignment_write_output.weight.zero_()

    def _pack(self, control: torch.Tensor, value_logits: torch.Tensor) -> torch.Tensor:
        padding = control.new_zeros(
            (*control.shape[:-1], self.hidden_size - control.shape[-1] - value_logits.shape[-1])
        )
        return torch.cat((control, value_logits.to(control.dtype), padding), dim=-1)

    def _unpack(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        control = state[..., :128]
        value_logits = state[..., 128:136].to(torch.float32)
        return control, value_logits

    def _factor_cells(
        self, cells: torch.Tensor, task_vector: torch.Tensor
    ) -> torch.Tensor:
        task = task_vector.unsqueeze(1).expand(-1, cells.shape[1], -1)
        control = cells.new_zeros((cells.shape[0], cells.shape[1], 128))
        position = self.alignment_cell_position(cells)
        value = self.alignment_cell_value(torch.cat((cells, task), dim=-1))
        return torch.cat((control, position, value), dim=-1).to(torch.float32)

    def initialize(
        self, cells: torch.Tensor, task_vector: torch.Tensor
    ) -> torch.Tensor:
        factor_cells = self._factor_cells(cells, task_vector)
        task_control = self.alignment_task_control(task_vector).to(torch.float32)
        control, value_logits = self.factorized_core.initialize(
            factor_cells, task_control
        )
        return self._pack(control, value_logits)

    def step(
        self,
        cells: torch.Tensor,
        tokens: torch.Tensor,
        task_vector: torch.Tensor,
        *,
        microstep: int,
        active: torch.Tensor | None = None,
        forced_opcode: int | None = None,
        forced_write_token: int | None = None,
        teacher_opcode_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if tokens.shape != (cells.shape[0], self.num_tokens, self.hidden_size):
            raise ValueError("aligned factorized token state has the wrong shape")
        control, value_logits = self._unpack(tokens)
        factor_cells = self._factor_cells(cells, task_vector)
        task_control = self.alignment_task_control(task_vector).to(torch.float32)
        source_position = self.alignment_source_position(task_vector).to(torch.float32)
        target_position = self.alignment_target_position(task_vector).to(torch.float32)
        next_control, next_values, factor_residual, core_output = (
            self.factorized_core.step(
                factor_cells,
                control,
                value_logits,
                task_control,
                source_position,
                target_position,
                microstep=microstep,
                teacher_opcode_indices=teacher_opcode_indices,
                forced_opcode=forced_opcode,
                forced_write_token=forced_write_token,
            )
        )
        value_residual = factor_residual[..., self.factorized_core.value_slice]
        residual = self.alignment_write_output(value_residual).to(cells.dtype)
        if active is None:
            gate = residual.new_ones((cells.shape[0],))
        else:
            if active.shape != (cells.shape[0],):
                raise ValueError("active gate must have shape [batch]")
            gate = active.to(residual.dtype)
        residual = residual * gate.view(-1, 1, 1)
        packed = self._pack(next_control, next_values)
        next_tokens = tokens + gate.view(-1, 1, 1) * (packed - tokens)
        probabilities = core_output["opcode_probabilities"]
        selected = core_output["opcode_indices"]
        load = torch.bincount(
            selected.reshape(-1),
            weights=gate.unsqueeze(1).expand(-1, self.num_tokens).reshape(-1).float(),
            minlength=self.num_opcodes,
        ).float()
        load = load / load.sum().clamp_min(1)
        entropy = -(
            probabilities * probabilities.clamp_min(1e-9).log()
        ).sum(-1)
        pointer = core_output["pointer_probabilities"]
        pointer_entropy = -(pointer * pointer.clamp_min(1e-9).log()).sum(-1)
        balance_loss = self.num_opcodes * torch.square(
            probabilities.mean((0, 1)) - 1.0 / self.num_opcodes
        ).sum()
        diagnostics = {
            "balance_loss": balance_loss,
            "opcode_entropy": entropy.mean().detach(),
            "pointer_entropy": pointer_entropy.mean().detach(),
            "opcode_load": load.detach(),
            "write_rate": (selected == self.WRITE_OPCODE).float().mean().detach(),
            "halt_rate": (selected == self.HALT_OPCODE).float().mean().detach(),
            "oracle_write_rate": residual.new_tensor(
                0.0 if forced_write_token is None else 1.0 / self.num_tokens,
                dtype=torch.float32,
            ),
            "token_update_rms": (next_tokens - tokens).float().square().mean().sqrt().detach(),
            "residual_rms": residual.float().square().mean().sqrt().detach(),
            "opcode_probabilities": probabilities,
            "opcode_logits": core_output["opcode_logits"],
            "pointer_probabilities": pointer,
            "opcode_indices": selected,
            "opcode_log_prob": torch.log_softmax(core_output["opcode_logits"], -1)
            .gather(-1, selected.unsqueeze(-1))
            .squeeze(-1),
        }
        return next_tokens, residual, diagnostics
